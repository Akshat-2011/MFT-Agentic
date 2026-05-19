import streamlit as st
import uuid
import re
from graph.builder import build_graph
from langgraph.types import Command
import traceback
from core.logging_config import get_logger

logger = get_logger(__name__)

st.set_page_config(page_title="FX Strategy Engine", layout="wide")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    logger.info("New session thread_id=%s", st.session_state.thread_id)
if "graph" not in st.session_state:
    logger.info("Building graph for the first time...")
    try:
        st.session_state.graph = build_graph()
        logger.info("Graph compiled successfully")
    except Exception as e:
        logger.error("Graph build failed: %s", e, exc_info=True)
        st.error(f"Pipeline error: {str(e)}")
        traceback.print_exc()
        st.session_state.interrupt_type = "error"
        st.session_state.pipeline_error = str(e)
        st.session_state.graph = None

graph = st.session_state.graph
thread_id = st.session_state.thread_id
config = {"configurable": {"thread_id": thread_id}}
logger.info("Session ready | thread_id=%s", thread_id)


# ── Query validation constants ───────────────────────────────────

# Demo scope: only these 4 major currencies
_SUPPORTED_CURRENCIES = {"USD", "EUR", "GBP", "JPY"}

# Known non-FX asset keywords (must be standalone words to avoid false positives)
_NON_FX_KEYWORDS = [
    "aapl", "tsla", "msft", "goog", "amzn", "nvda", "apple", "microsoft",
    "btc", "bitcoin", "eth", "ethereum", "crypto", "cryptocurrency",
    "spy", "qqq", "voo", "vti", "s&p", "nasdaq",
    "gold", "silver", "oil", "commodity", "commodities",
    "stock", "stocks", "equity", "equities", "share", "shares",
    "bond", "bonds", "treasury",
]

_MIN_QUERY_LENGTH = 15
_MAX_QUERY_LENGTH = 1000


def _extract_currencies_from_query(query: str) -> set[str]:
    """Extract known 3-letter currency codes from query text.

    Matches codes that appear as standalone words, in common pair formats (EURUSD),
    or separated by / or -.
    """
    query_upper = query.upper().replace("/", " ").replace("-", " ")
    currencies = set()
    all_major_currencies = {
        "USD", "EUR", "GBP", "JPY", "AUD", "NZD", "CAD", "CHF",
        "CNY", "SEK", "NOK", "SGD", "HKD", "MXN", "ZAR", "TRY",
    }

    # Method 1: Match as standalone words (surrounded by spaces or boundaries)
    for curr in all_major_currencies:
        pattern = r"\b" + curr + r"\b"
        if re.search(pattern, query_upper):
            currencies.add(curr)

    # Method 2: Extract from 6-char pair patterns like EURUSD, GBPJPY
    pair_pattern = r"\b([A-Z]{3})([A-Z]{3})\b"
    for base, quote in re.findall(pair_pattern, query_upper):
        if base in all_major_currencies:
            currencies.add(base)
        if quote in all_major_currencies:
            currencies.add(quote)

    return currencies


def _validate_query(query: str) -> tuple[bool, str]:
    """Validate user query before sending to pipeline.

    Returns (is_valid, error_message).
    """
    query_clean = query.strip()

    # 1. Empty query
    if not query_clean:
        return False, "Query cannot be empty. Please describe your FX strategy idea."

    # 2. Too short
    if len(query_clean) < _MIN_QUERY_LENGTH:
        return False, (
            f"Query is too short ({len(query_clean)} chars). "
            "Please provide more detail: currency pair, signal type, session, and risk constraints."
        )

    # 3. Too long
    if len(query_clean) > _MAX_QUERY_LENGTH:
        return False, (
            f"Query is too long ({len(query_clean)} chars). "
            "Please summarize your strategy idea in under 200 words."
        )

    # 4. Repeated query
    last_query = st.session_state.get("last_submitted_query", "")
    if query_clean == last_query:
        return False, "You already submitted this query. Please modify your request or wait for results."

    # 5. Non-FX asset keywords
    query_lower = query_clean.lower()
    for keyword in _NON_FX_KEYWORDS:
        if keyword in query_lower:
            return False, (
                f"'{keyword.upper()}' is not supported. "
                "This system only generates FX (forex) trading strategies. "
                "Please query about currency pairs like EUR/USD, GBP/USD, or USD/JPY."
            )

    # 6. Out-of-scope currency pairs
    found_currencies = _extract_currencies_from_query(query_clean)
    unsupported = found_currencies - _SUPPORTED_CURRENCIES
    if unsupported:
        unsupported_list = ", ".join(sorted(unsupported))
        supported_pairs = "EURUSD, GBPUSD, USDJPY, EURGBP, EURJPY, GBPJPY"
        return False, (
            f"Currency code(s) {unsupported_list} are out of scope for this demo. "
            f"Supported pairs: {supported_pairs}. "
            "Please query about major currency pairs only."
        )

    return True, ""


def _resume_and_check_interrupts(decision):
    """Resume the graph with a user decision and check for next interrupts."""
    logger.info("Resuming graph with decision keys=%s", list(decision.keys()))
    try:
        event_count = 0
        for event in graph.stream(Command(resume=decision), config, stream_mode="values"):
            st.session_state.last_state = event
            event_count += 1
            logger.debug("Resume event #%d keys=%s", event_count, list(event.keys()))
        logger.info("Resume streaming complete | events=%d", event_count)

        state = graph.get_state(config)
        interrupts = []
        for task in state.tasks:
            for interrupt in task.interrupts:
                interrupts.append(interrupt.value)

        if interrupts:
            gate_type = interrupts[0]["type"]
            logger.info("Next interrupt | type=%s", gate_type)
            st.session_state.interrupt_data = interrupts[0]
            st.session_state.interrupt_type = gate_type
        else:
            logger.info("No more interrupts — pipeline complete")
            st.session_state.pop("interrupt_type", None)

        st.rerun()
    except Exception as e:
        logger.error("Resume failed: %s", e, exc_info=True)
        st.error(f"Pipeline error: {str(e)}")
        traceback.print_exc()
        st.session_state.interrupt_type = "error"
        st.session_state.pipeline_error = str(e)


st.title("FX Strategy Generation Engine")

# --- Query Input ---
raw_query = st.text_area(
    "Research Query",
    "I want mean-reversion strategies on EUR/USD during London session, max 10% drawdown, holding 2-6 hours",
    height=80,
)

# --- Run Pipeline Button ---
if st.button("Run Pipeline"):
    logger.info("=" * 60)
    logger.info("Run Pipeline clicked | query=%s", raw_query[:80])

    # Validate query before any LLM call
    is_valid, error_msg = _validate_query(raw_query)
    if not is_valid:
        logger.warning("Query rejected | reason=%s", error_msg[:100])
        st.warning(error_msg)
        st.stop()

    # Query passed validation — remember it for duplicate detection
    st.session_state.last_submitted_query = raw_query.strip()
    st.session_state.running = True
    st.session_state.raw_query = raw_query
    for key in ["interrupt_data", "interrupt_type", "last_state", "final_cards"]:
        st.session_state.pop(key, None)

    try:
        event_count = 0
        # Run up to first interrupt (planner + research + gate 1)
        for event in graph.stream({"raw_query": raw_query}, config, stream_mode="values"):
            st.session_state.last_state = event
            event_count += 1
            keys = list(event.keys())
            logger.info("Event #%d | keys=%s", event_count, keys)
            if "research_plan" in event:
                plan = event["research_plan"]
                logger.info("  -> Planner done | theme=%s pairs=%s",
                            plan.get("theme", "N/A"),
                            plan.get("target_pairs", []))
            if "candidate_hypotheses" in event:
                hyps = event["candidate_hypotheses"]
                logger.info("  -> Research done | hypotheses=%d", len(hyps))
                for i, h in enumerate(hyps):
                    logger.info("     #%d %s | pairs=%s conf=%.2f",
                                i + 1, h.get("title", "N/A"),
                                h.get("currency_pairs", []),
                                h.get("confidence", 0))

        state = graph.get_state(config)
        # Look for interrupts across all tasks
        interrupts = []
        for task in state.tasks:
            for interrupt in task.interrupts:
                interrupts.append(interrupt.value)
        if interrupts:
            gate_type = interrupts[0]["type"]
            logger.info("Pipeline paused at %s", gate_type)
            st.session_state.interrupt_data = interrupts[0]
            st.session_state.interrupt_type = gate_type
        else:
            logger.info("Pipeline finished with no interrupts")
    except Exception as e:
        logger.error("Pipeline error: %s", e, exc_info=True)
        st.error(f"Pipeline error: {str(e)}")
        traceback.print_exc()
        st.session_state.interrupt_type = "error"
        st.session_state.pipeline_error = str(e)

# --- Planner Preview ---
if "last_state" in st.session_state:
    plan = st.session_state.last_state.get("research_plan")
    if plan:
        with st.expander("Planner Preview", expanded=True):
            st.write(f"**Theme:** {plan.get('theme', 'N/A')}")
            st.write(f"**Pairs:** {', '.join(plan.get('target_pairs', [])) or 'Any'}")
            st.write(f"**Horizon:** {plan.get('preferred_horizon', 'Any')}")
            st.write(f"**Sources:** {', '.join(plan.get('data_sources_needed', []))}")
            st.write(f"**Hypotheses:** {plan.get('num_hypotheses_requested', 3)}")

# --- Human Gate #1 (Single-select from 3 hypotheses) ---
if st.session_state.get("interrupt_type") == "gate_1":
    interrupt_data = st.session_state.interrupt_data
    hypotheses = interrupt_data["hypotheses"]
    
    st.header("Human Gate #1 — Select One Hypothesis")
    
    # Display all 3 for context
    for idx, h in enumerate(hypotheses):
        score = h.get("data_support_score", 0.0)
        notes = h.get("validation_notes", "")
        
        with st.container():
            cols = st.columns([0.1, 0.9])
            with cols[0]:
                if score >= 0.5:
                    st.success(f"{score:.2f}")
                elif score >= 0.3:
                    st.warning(f"{score:.2f}")
                else:
                    st.error(f"{score:.2f}")
            with cols[1]:
                st.subheader(f"{idx+1}. {h['title']}")
            st.write(h['rationale'])
            st.caption(f"Pairs: {', '.join(h['currency_pairs'])} | Horizon: {h['signal_horizon']} | Confidence: {h['confidence']}")
            if notes:
                st.info(f"Data check: {notes}")
            if score < 0.3:
                st.error("⚠️ Weak data support — this hypothesis contradicts recent price behaviour. Proceed with caution.")
    
    scores = [h.get("data_support_score", 0.0) for h in hypotheses]
    if all(s < 0.3 for s in scores):
        st.error("⚠️ **Warning:** None of these hypotheses have strong data support. The price data contradicts all proposed edges. Rejecting all and trying a different query is recommended.")
    
    # Enforce exactly 1 selection
    selected_idx = st.radio(
        "Select one hypothesis to develop into a strategy:",
        options=range(len(hypotheses)),
        format_func=lambda i: f"Hypothesis #{i+1}: {hypotheses[i]['title']}"
    )
    
    notes = st.text_area("Notes / Modifications", key="gate1_notes")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("Approve Selected", key="approve_single"):
            logger.info("Gate #1 | Approve hypothesis #%d notes=%s", selected_idx, bool(notes))
            decision = {"approved_indices": [selected_idx], "notes": notes}
            _resume_and_check_interrupts(decision)

    with col2:
        if st.button("Reject & Redirect", key="gate1_reject"):
            logger.info("Gate #1 | Reject & Redirect requested")
            st.session_state.show_redirect_input = True

    with col3:
        if st.button("Reject & Stop", key="gate1_stop"):
            logger.info("Gate #1 | Reject & Stop")
            decision = {"reject": "stop", "notes": notes}
            _resume_and_check_interrupts(decision)

    # Redirect input field (appears after clicking Reject & Redirect)
    if st.session_state.get("show_redirect_input"):
        new_query = st.text_input("New Query", key="new_query_input")
        if new_query and st.button("Submit New Query", key="submit_new"):
            logger.info("Gate #1 | Redirect to new query=%s", new_query[:80])
            decision = {"reject": "redirect", "new_direction": new_query, "notes": notes}
            st.session_state.show_redirect_input = False
            _resume_and_check_interrupts(decision)

# --- Human Gate #2 (per pipeline) ---
if st.session_state.get("interrupt_type") == "gate_2":
    interrupt_data = st.session_state.interrupt_data

    st.header("Human Gate #2 — Select Strategy Version")
    exit_reason = interrupt_data["exit_reason"]
    attempts = interrupt_data.get("attempts", [])

    st.write(f"**Exit Reason:** {exit_reason}")

    def _verdict_color(verdict: str) -> str:
        v = verdict.upper()
        if v == "PASS":
            return "green"
        if v == "CONDITIONAL":
            return "orange"
        return "red"

    def _verdict_icon(verdict: str) -> str:
        v = verdict.upper()
        if v == "PASS":
            return "🟢"
        if v == "CONDITIONAL":
            return "🟡"
        return "🔴"

    def _render_critique(crit: dict, attempt_label: str, current: bool = False):
        verdict = crit.get("verdict", "UNKNOWN")
        color = _verdict_color(verdict)
        icon = _verdict_icon(verdict)

        if current:
            st.markdown(
                f"<h4>{icon} {attempt_label} &nbsp;"
                f"<span style='background:{color}; color:white; padding:2px 8px; border-radius:4px; font-size:0.7em;'>CURRENT ATTEMPT</span></h4>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(f"<h4>{icon} {attempt_label}</h4>", unsafe_allow_html=True)

        reasoning = crit.get("reasoning", "No reasoning provided.")
        if reasoning:
            st.markdown(f"**Reasoning:** {reasoning}")

        issues = crit.get("specific_issues", [])
        if issues:
            st.markdown("**Issues Found:**")
            for issue in issues:
                issue_title = issue.get("issue", "Unknown Issue")
                desc = issue.get("description", "No description.")
                st.markdown(f"- **{issue_title}:** {desc}")
        else:
            st.markdown("*No specific issues raised.*")

    if not attempts:
        st.error("No attempts available.")
        selected_idx = 0
    else:
        options = []
        for att in attempts:
            attempt_num = att["attempt"]
            crit = att["critique"]
            res = att["results"]
            verdict = crit.get("verdict", "UNKNOWN")
            icon = _verdict_icon(verdict)
            sharpe = res.get("sharpe_ratio", 0)
            trades = res.get("total_trades", 0)
            net = res.get("net_pnl_pips_after_costs", 0)
            label = (
                f"{icon} Attempt {attempt_num} — {verdict} | "
                f"Sharpe: {sharpe:.2f} | Trades: {trades} | Net: {net:+.1f} pips"
            )
            options.append(label)

        selected_idx = st.radio(
            "Select a version to approve:",
            range(len(options)),
            format_func=lambda i: options[i],
        )
        selected_attempt = attempts[selected_idx]

        with st.expander("Strategy Spec", expanded=True):
            st.json(selected_attempt["spec"])

        with st.expander("Backtest Results", expanded=False):
            st.json(selected_attempt["results"])

        with st.expander("Risk Critic Critique", expanded=False):
            _render_critique(
                selected_attempt["critique"],
                attempt_label=f"Attempt {selected_attempt['attempt']}",
                current=False,
            )

    notes = st.text_area("Notes", key="gate2_notes")
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Approve Selected Version"):
            logger.info("Gate #2 | Approve version index=%d", selected_idx)
            decision = {"action": "approve", "notes": notes, "selected_version_index": selected_idx}
            _resume_and_check_interrupts(decision)
    with c2:
        if st.button("Request Modifications"):
            logger.info("Gate #2 | Modify requested")
            decision = {"action": "modify", "notes": notes}
            _resume_and_check_interrupts(decision)
    with c3:
        if st.button("Reject"):
            logger.info("Gate #2 | Reject")
            decision = {"action": "reject", "notes": notes}
            _resume_and_check_interrupts(decision)

# --- Final Output ---
if "last_state" in st.session_state:
    final = st.session_state.last_state
    cards = final.get("final_strategy_cards", [])
    if cards:
        logger.info("Displaying %d final strategy card(s)", len(cards))
        st.header("Final Strategy Cards")
        for i, card in enumerate(cards, 1):
            with st.expander(f"Strategy {i}", expanded=True):
                st.markdown(card)

# --- Error Display ---
if st.session_state.get("interrupt_type") == "error":
    err = st.session_state.get('pipeline_error', 'Unknown error')
    logger.error("UI showing error: %s", err)
    st.error(f"Pipeline failed: {err}")

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Retry Last Query", key="retry_error"):
            last_query = st.session_state.get("raw_query", "")
            if last_query:
                logger.info("Retrying last query after error | query=%s", last_query[:80])
                st.session_state.pop("interrupt_type", None)
                st.session_state.pop("pipeline_error", None)
                st.session_state.pop("last_submitted_query", None)  # Allow re-submission
                st.rerun()
            else:
                st.warning("No previous query to retry. Please enter a new query.")
    with c2:
        if st.button("Clear Error & Restart", key="clear_error"):
            logger.info("Clearing error and restarting session")
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

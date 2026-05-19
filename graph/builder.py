from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt
from core.state import StrategyState
from core.logging_config import get_logger

logger = get_logger(__name__)


# ── Routing functions ─────────────────────────────────────────────

def route_after_planner(state: StrategyState):
    """Route after planner: continue or stop on validation error."""
    if state.get("validation_error"):
        logger.info("Router | Planner -> END (validation_error)")
        return END
    logger.info("Router | Planner -> data_router")
    return "data_router"


def route_after_gate1(state: StrategyState):
    """Route after human gate 1: redirect, pipeline, or end."""
    if state.get("pipeline_stopped"):
        logger.info("Router | Gate1 -> END (pipeline_stopped)")
        return END
    if state.get("approved_hypothesis_indices"):
        logger.info("Router | Gate1 -> prepare_pipeline_data")
        return "prepare_pipeline_data"
    # Redirect: raw_query was changed by rejection
    plan = state.get("research_plan") or {}
    if state.get("raw_query") != plan.get("theme", ""):
        logger.info("Router | Gate1 -> planner (redirect)")
        return "planner"
    logger.info("Router | Gate1 -> END (default)")
    return END


def should_continue_after_critic(state: StrategyState) -> str:
    critique = state["critique_history"][-1] if state["critique_history"] else None
    attempt = state["attempt"]

    if not critique:
        logger.info("Router | Critic -> human_gate_2 (no critique)")
        return "human_gate_2"

    verdict = critique["verdict"]

    if verdict in ("PASS", "CONDITIONAL"):
        logger.info("Router | Critic -> human_gate_2 (verdict=%s)", verdict)
        return "human_gate_2"

    if len(state["critique_history"]) >= 2:
        prev_issues = {i["issue"] for i in state["critique_history"][-2].get("specific_issues", [])}
        curr_issues = {i["issue"] for i in critique.get("specific_issues", [])}
        if prev_issues == curr_issues and len(curr_issues) > 0:
            logger.info("Router | Critic -> human_gate_2 (stuck loop)")
            return "human_gate_2"

    if attempt >= 3:
        logger.info("Router | Critic -> human_gate_2 (max_attempts=%d)", attempt)
        return "human_gate_2"

    logger.info("Router | Critic -> strategy_designer (attempt=%d)", attempt)
    return "strategy_designer"


def route_after_gate2(state: StrategyState):
    action = state.get("human_decision_gate2", "")
    if action == "approve":
        logger.info("Router | Gate2 -> strategy_card_writer")
        return "strategy_card_writer"
    if action == "modify":
        logger.info("Router | Gate2 -> strategy_designer")
        return "strategy_designer"
    logger.info("Router | Gate2 -> END (action=%s)", action or "reject")
    return END


# ── Node functions (module-level for testability) ─────────────────

def human_gate_1(state: StrategyState):
    """Gate 1: hypothesis selection / redirect / stop."""
    logger.info("Node | human_gate_1 | waiting for user decision...")
    decision = interrupt({
        "type": "gate_1",
        "hypotheses": state["candidate_hypotheses"],
        "research_plan": state["research_plan"],
    })
    action = "stop" if decision.get("reject") == "stop" else \
             "redirect" if decision.get("reject") == "redirect" else "approve"
    logger.info("Node | human_gate_1 | user action=%s", action)

    # Explicit stop: end pipeline with no output
    if decision.get("reject") == "stop":
        return {
            "approved_hypothesis_indices": [],
            "human_notes_gate1": decision.get("notes", ""),
            "pipeline_stopped": True,
        }

    # Redirect: loop back to research with new query
    if decision.get("reject") == "redirect":
        return {
            "raw_query": decision["new_direction"],
            "approved_hypothesis_indices": [],
            "human_notes_gate1": decision.get("notes", ""),
            "pipeline_stopped": False,
        }

    # Approval: proceed with selected hypothesis
    indices = decision.get("approved_indices", [])
    notes = decision.get("notes", "")

    return {
        "approved_hypothesis_indices": indices,
        "human_notes_gate1": notes,
        "pipeline_stopped": False,
    }


def prepare_pipeline_data(state: StrategyState):
    """Extract approved hypothesis and initialize pipeline fields."""
    idx = state["approved_hypothesis_indices"][0]
    hyp = state["candidate_hypotheses"][idx]
    title = hyp.get("title", "N/A") if isinstance(hyp, dict) else getattr(hyp, "title", "N/A")
    pairs = hyp.get("currency_pairs", []) if isinstance(hyp, dict) else getattr(hyp, "currency_pairs", [])
    logger.info("Node | prepare_pipeline_data | hypothesis=%s pair=%s", title, pairs)
    return {
        "hypothesis": hyp,
        "attempt": 0,
        "strategy_versions": [],
        "critique_history": [],
        "current_strategy_spec": {},
        "current_backtest_results": {},
        "backtest_results_versions": [],
        "backtest_code": "",
        "backtest_error": "",
        "loop_exit_reason": "",
        "human_decision_gate2": "",
        "human_notes_gate2": "",
        "strategy_card": "",
        "pipeline_results": [],
    }


def human_gate_2(state: StrategyState):
    """Gate 2: strategy approval after critic evaluation."""
    critique = state["critique_history"][-1] if state["critique_history"] else {}
    verdict = critique.get("verdict", "UNKNOWN")
    attempt = state["attempt"]

    if verdict in ("PASS", "CONDITIONAL"):
        exit_reason = verdict.lower()
    elif attempt >= 3:
        exit_reason = "max_attempts"
    else:
        if len(state["critique_history"]) >= 2:
            prev = {i["issue"] for i in state["critique_history"][-2].get("specific_issues", [])}
            curr = {i["issue"] for i in critique.get("specific_issues", [])}
            exit_reason = "stuck" if prev == curr else "fail"
        else:
            exit_reason = "fail"

    logger.info("Node | human_gate_2 | verdict=%s attempt=%d exit_reason=%s",
                verdict, attempt, exit_reason)

    attempts = []
    for i, (spec, crit, res) in enumerate(zip(
        state["strategy_versions"],
        state["critique_history"],
        state.get("backtest_results_versions", [])
    ), 1):
        attempts.append({
            "attempt": i,
            "spec": spec,
            "critique": crit,
            "results": res,
        })

    decision = interrupt({
        "type": "gate_2",
        "exit_reason": exit_reason,
        "attempts": attempts,
    })
    logger.info("Node | human_gate_2 | user action=%s", decision.get("action", "N/A"))

    result = {
        "human_decision_gate2": decision["action"],
        "human_notes_gate2": decision.get("notes", ""),
        "loop_exit_reason": exit_reason,
    }

    selected_idx = decision.get("selected_version_index")
    if selected_idx is not None and decision["action"] == "approve":
        if 0 <= selected_idx < len(state["strategy_versions"]):
            result["current_strategy_spec"] = state["strategy_versions"][selected_idx]
            result["current_backtest_results"] = state["backtest_results_versions"][selected_idx]
            logger.info("Node | human_gate_2 | approved version index=%d", selected_idx)

    return result


def finalize(state: StrategyState):
    """Extract strategy cards from pipeline results."""
    cards = []
    for result in state.get("pipeline_results", []):
        if result.get("strategy_card"):
            cards.append(result["strategy_card"])
    logger.info("Node | finalize | strategy_cards=%d", len(cards))
    return {"final_strategy_cards": cards}


# ── Graph builder ─────────────────────────────────────────────────

def build_graph():
    from agents.planner import planner_node
    from agents.data_router import data_router_node
    from agents.source_parser import source_parser_node
    from agents.research import research_node
    from agents.hypothesis_validator import hypothesis_validator_node
    from agents.strategy_designer import strategy_designer_node
    from agents.backtest import backtest_node
    from agents.risk_critic import risk_critic_node
    from agents.strategy_card import strategy_card_node

    builder = StateGraph(StrategyState)

    builder.add_node("planner", planner_node)
    builder.add_node("data_router", data_router_node)
    builder.add_node("source_parser", source_parser_node)
    builder.add_node("research", research_node)
    builder.add_node("hypothesis_validator", hypothesis_validator_node)
    builder.add_node("human_gate_1", human_gate_1)
    builder.add_node("prepare_pipeline_data", prepare_pipeline_data)
    builder.add_node("strategy_designer", strategy_designer_node)
    builder.add_node("backtest", backtest_node)
    builder.add_node("risk_critic", risk_critic_node)
    builder.add_node("human_gate_2", human_gate_2)
    builder.add_node("strategy_card_writer", strategy_card_node)
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", route_after_planner, {
        "data_router": "data_router",
        END: END,
    })
    builder.add_edge("data_router", "source_parser")
    builder.add_edge("source_parser", "research")
    builder.add_edge("research", "hypothesis_validator")
    builder.add_edge("hypothesis_validator", "human_gate_1")
    builder.add_conditional_edges("human_gate_1", route_after_gate1, {
        "planner": "planner",
        "prepare_pipeline_data": "prepare_pipeline_data",
        END: END,
    })
    builder.add_edge("prepare_pipeline_data", "strategy_designer")
    builder.add_edge("strategy_designer", "backtest")
    builder.add_edge("backtest", "risk_critic")
    builder.add_conditional_edges("risk_critic", should_continue_after_critic, {
        "human_gate_2": "human_gate_2",
        "strategy_designer": "strategy_designer",
    })
    builder.add_conditional_edges("human_gate_2", route_after_gate2, {
        "strategy_card_writer": "strategy_card_writer",
        "strategy_designer": "strategy_designer",
        END: END,
    })
    builder.add_edge("strategy_card_writer", "finalize")
    builder.add_edge("finalize", END)

    checkpointer = MemorySaver()
    logger.info("Graph build complete | nodes=%d", len(builder.nodes))
    return builder.compile(checkpointer=checkpointer)

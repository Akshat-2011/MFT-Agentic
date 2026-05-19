from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt
from typing_extensions import TypedDict


class PipelineState(TypedDict):
    hypothesis: dict
    human_notes_gate1: str
    attempt: int
    strategy_versions: list[dict]
    critique_history: list[dict]
    current_strategy_spec: dict
    current_backtest_results: dict
    backtest_results_versions: list[dict]
    backtest_code: str
    backtest_error: str
    loop_exit_reason: str
    human_decision_gate2: str
    human_notes_gate2: str
    strategy_card: str
    pipeline_results: list[dict]


# ── Routing & node functions (module-level for testability) ───────

def should_continue_after_critic(state: PipelineState) -> str:
    critique = state["critique_history"][-1] if state["critique_history"] else None
    attempt = state["attempt"]

    if not critique:
        return "human_gate_2"

    verdict = critique["verdict"]

    if verdict in ("PASS", "CONDITIONAL"):
        return "human_gate_2"

    if attempt >= 3:
        return "human_gate_2"

    if len(state["critique_history"]) >= 2:
        prev_issues = {i["issue"] for i in state["critique_history"][-2].get("specific_issues", [])}
        curr_issues = {i["issue"] for i in critique.get("specific_issues", [])}
        if prev_issues == curr_issues and len(curr_issues) > 0:
            return "human_gate_2"

    return "strategy_designer"


def human_gate_2(state: PipelineState):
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

    return result


# ── Graph builder ─────────────────────────────────────────────────

def build_pipeline_subgraph():
    from agents.strategy_designer import strategy_designer_node
    from agents.backtest import backtest_node
    from agents.risk_critic import risk_critic_node
    from agents.strategy_card import strategy_card_node

    builder = StateGraph(PipelineState)
    builder.add_node("strategy_designer", strategy_designer_node)
    builder.add_node("backtest", backtest_node)
    builder.add_node("risk_critic", risk_critic_node)
    builder.add_node("human_gate_2", human_gate_2)
    builder.add_node("strategy_card_writer", strategy_card_node)

    builder.add_edge(START, "strategy_designer")
    builder.add_edge("strategy_designer", "backtest")
    builder.add_edge("backtest", "risk_critic")
    builder.add_conditional_edges("risk_critic", should_continue_after_critic, {
        "human_gate_2": "human_gate_2",
        "strategy_designer": "strategy_designer",
    })
    builder.add_conditional_edges("human_gate_2", lambda s: "strategy_card_writer" if s["human_decision_gate2"] == "approve" else "strategy_designer" if s["human_decision_gate2"] == "modify" else END, {
        "strategy_card_writer": "strategy_card_writer",
        "strategy_designer": "strategy_designer",
        END: END,
    })
    builder.add_edge("strategy_card_writer", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)

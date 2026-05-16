from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import interrupt, Send
from core.state import StrategyState

def build_graph():
    from agents.planner import planner_node
    from agents.data_router import data_router_node
    from agents.source_parser import source_parser_node
    from agents.research import research_node
    from graph.subgraph import build_pipeline_subgraph
    
    pipeline_subgraph = build_pipeline_subgraph()
    
    def human_gate_1(state: StrategyState):
        decision = interrupt({
            "type": "gate_1",
            "hypotheses": state["candidate_hypotheses"],
            "research_plan": state["research_plan"],
        })
        
        if decision.get("reject"):
            return {
                "raw_query": decision["new_direction"],
                "approved_hypothesis_indices": [],
                "human_notes_gate1": decision.get("notes", ""),
            }
        
        indices = decision.get("approved_indices", [])
        notes = decision.get("notes", "")
        
        return {
            "approved_hypothesis_indices": indices,
            "human_notes_gate1": notes,
        }
    
    def route_after_gate1(state: StrategyState):
        """Route after human gate 1: redirect, pipeline, or end."""
        if state.get("approved_hypothesis_indices") == []:
            # Check if user provided a new direction (reject + redirect)
            if state.get("raw_query") != state.get("research_plan", {}).get("theme", ""):
                return "research"
            return END
        return "prepare_pipeline"
    
    def prepare_pipeline(state: StrategyState):
        """Pass-through node before spawning parallel pipelines."""
        return {}
    
    def spawn_pipelines(state: StrategyState):
        """Send each approved hypothesis to its own pipeline subgraph."""
        sends = []
        for idx in state["approved_hypothesis_indices"]:
            hyp = state["candidate_hypotheses"][idx]
            sends.append(Send("pipeline", {
                "hypothesis": hyp,
                "human_notes_gate1": state.get("human_notes_gate1", ""),
                "attempt": 0,
                "strategy_versions": [],
                "critique_history": [],
                "current_strategy_spec": {},
                "current_backtest_results": {},
                "backtest_code": "",
                "backtest_error": "",
                "loop_exit_reason": "",
                "human_decision_gate2": "",
                "human_notes_gate2": "",
                "strategy_card": "",
                "pipeline_results": [],
            }))
        return sends
    
    def aggregate_results(state: StrategyState):
        """Collect results from parallel pipelines into final strategy cards."""
        cards = []
        for result in state.get("pipeline_results", []):
            if result.get("strategy_card"):
                cards.append(result["strategy_card"])
        return {"final_strategy_cards": cards}
    
    builder = StateGraph(StrategyState)
    
    builder.add_node("planner", planner_node)
    builder.add_node("data_router", data_router_node)
    builder.add_node("source_parser", source_parser_node)
    builder.add_node("research", research_node)
    builder.add_node("human_gate_1", human_gate_1)
    builder.add_node("prepare_pipeline", prepare_pipeline)
    builder.add_node("pipeline", pipeline_subgraph)
    builder.add_node("aggregate", aggregate_results)
    
    builder.add_edge(START, "planner")
    builder.add_edge("planner", "data_router")
    builder.add_edge("data_router", "source_parser")
    builder.add_edge("source_parser", "research")
    builder.add_edge("research", "human_gate_1")
    builder.add_conditional_edges("human_gate_1", route_after_gate1, {
        "research": "research",
        "prepare_pipeline": "prepare_pipeline",
        END: END,
    })
    builder.add_conditional_edges("prepare_pipeline", spawn_pipelines, {
        "pipeline": "pipeline",
    })
    builder.add_edge("pipeline", "aggregate")
    builder.add_edge("aggregate", END)
    
    checkpointer = SqliteSaver.from_conn_string("checkpoints.db")
    return builder.compile(checkpointer=checkpointer)

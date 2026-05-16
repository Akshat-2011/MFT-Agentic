import streamlit as st
import uuid
from graph.builder import build_graph
from langgraph.types import Command
import traceback

st.set_page_config(page_title="FX Strategy Engine", layout="wide")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "graph" not in st.session_state:
    try:
        st.session_state.graph = build_graph()
    except Exception as e:
        st.error(f"Pipeline error: {str(e)}")
        traceback.print_exc()
        st.session_state.interrupt_type = "error"
        st.session_state.pipeline_error = str(e)
        st.session_state.graph = None

graph = st.session_state.graph
thread_id = st.session_state.thread_id
config = {"configurable": {"thread_id": thread_id}}

st.title("FX Strategy Generation Engine")

# --- Query Input ---
raw_query = st.text_area(
    "Research Query",
    "I want mean-reversion strategies on EUR/USD during London session, max 10% drawdown, holding 2-6 hours",
    height=80,
)

# --- Run Pipeline Button ---
if st.button("Run Pipeline"):
    st.session_state.running = True
    st.session_state.raw_query = raw_query
    for key in ["interrupt_data", "interrupt_type", "last_state", "final_cards"]:
        st.session_state.pop(key, None)
    
    try:
        # Run up to first interrupt (planner + research + gate 1)
        for event in graph.stream({"raw_query": raw_query}, config, stream_mode="values"):
            st.session_state.last_state = event
        
        state = graph.get_state(config)
        # Look for interrupts across all tasks
        interrupts = []
        for task in state.tasks:
            for interrupt in task.interrupts:
                interrupts.append(interrupt.value)
        if interrupts:
            st.session_state.interrupt_data = interrupts[0]
            st.session_state.interrupt_type = interrupts[0]["type"]
    except Exception as e:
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

# --- Human Gate #1 ---
if st.session_state.get("interrupt_type") == "gate_1":
    interrupt_data = st.session_state.interrupt_data
    
    st.header("Human Gate #1 — Select Hypotheses")
    hypotheses = interrupt_data["hypotheses"]
    
    selected_indices = []
    for idx, h in enumerate(hypotheses):
        col1, col2 = st.columns([1, 4])
        with col1:
            if st.checkbox(f"Select #{idx+1}", key=f"select_{idx}"):
                selected_indices.append(idx)
        with col2:
            st.subheader(f"{idx+1}. {h['title']}")
            st.write(h['rationale'])
            st.caption(f"Pairs: {', '.join(h['currency_pairs'])} | Horizon: {h['signal_horizon']} | Confidence: {h['confidence']}")
    
    notes = st.text_area("Notes / Modifications", key="gate1_notes")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Approve Selected", key="approve_selected") and selected_indices:
            decision = {"approved_indices": selected_indices, "notes": notes}
            try:
                for event in graph.stream(Command(resume=decision), config, stream_mode="values"):
                    st.session_state.last_state = event
                # Check for next interrupts (e.g., gate 2)
                state = graph.get_state(config)
                interrupts = []
                for task in state.tasks:
                    for interrupt in task.interrupts:
                        interrupts.append(interrupt.value)
                if interrupts:
                    st.session_state.interrupt_data = interrupts[0]
                    st.session_state.interrupt_type = interrupts[0]["type"]
                else:
                    st.session_state.pop("interrupt_type", None)
                st.rerun()
            except Exception as e:
                st.error(f"Pipeline error: {str(e)}")
                traceback.print_exc()
                st.session_state.interrupt_type = "error"
                st.session_state.pipeline_error = str(e)
    with col2:
        if st.button("Reject All & Redirect", key="gate1_reject"):
            new_query = st.text_input("New Query", key="new_query_input")
            if new_query and st.button("Submit New Query", key="submit_new"):
                decision = {"reject": True, "new_direction": new_query, "notes": notes}
                try:
                    for event in graph.stream(Command(resume=decision), config, stream_mode="values"):
                        st.session_state.last_state = event
                    state = graph.get_state(config)
                    interrupts = []
                    for task in state.tasks:
                        for interrupt in task.interrupts:
                            interrupts.append(interrupt.value)
                    if interrupts:
                        st.session_state.interrupt_data = interrupts[0]
                        st.session_state.interrupt_type = interrupts[0]["type"]
                    else:
                        st.session_state.pop("interrupt_type", None)
                    st.rerun()
                except Exception as e:
                    st.error(f"Pipeline error: {str(e)}")
                    traceback.print_exc()
                    st.session_state.interrupt_type = "error"
                    st.session_state.pipeline_error = str(e)

# --- Human Gate #2 (per pipeline) ---
if st.session_state.get("interrupt_type") == "gate_2":
    interrupt_data = st.session_state.interrupt_data
    
    st.header("Human Gate #2 — Strategy Approval")
    strategy = interrupt_data["strategy"]
    results = interrupt_data["results"]
    critique = interrupt_data["critique"]
    exit_reason = interrupt_data["exit_reason"]
    iteration_history = interrupt_data.get("iteration_history", [])
    
    st.subheader("Strategy Spec")
    st.json(strategy)
    
    st.subheader("Backtest Results")
    st.json(results)
    
    st.subheader("Critic Verdict")
    st.write(f"**Exit Reason:** {exit_reason}")
    st.json(critique)
    
    if iteration_history:
        st.subheader("Iteration History")
        for i, (spec, crit) in enumerate(iteration_history, 1):
            st.write(f"Attempt {i}: {crit.get('verdict', 'N/A')}")
    
    notes = st.text_area("Notes", key="gate2_notes")
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Approve for Paper Trading"):
            decision = {"action": "approve", "notes": notes}
            try:
                for event in graph.stream(Command(resume=decision), config, stream_mode="values"):
                    st.session_state.last_state = event
                state = graph.get_state(config)
                interrupts = []
                for task in state.tasks:
                    for interrupt in task.interrupts:
                        interrupts.append(interrupt.value)
                if interrupts:
                    st.session_state.interrupt_data = interrupts[0]
                    st.session_state.interrupt_type = interrupts[0]["type"]
                else:
                    st.session_state.pop("interrupt_type", None)
                st.rerun()
            except Exception as e:
                st.error(f"Pipeline error: {str(e)}")
                traceback.print_exc()
                st.session_state.interrupt_type = "error"
                st.session_state.pipeline_error = str(e)
    with c2:
        if st.button("Request Modifications"):
            decision = {"action": "modify", "notes": notes}
            try:
                for event in graph.stream(Command(resume=decision), config, stream_mode="values"):
                    st.session_state.last_state = event
                state = graph.get_state(config)
                interrupts = []
                for task in state.tasks:
                    for interrupt in task.interrupts:
                        interrupts.append(interrupt.value)
                if interrupts:
                    st.session_state.interrupt_data = interrupts[0]
                    st.session_state.interrupt_type = interrupts[0]["type"]
                else:
                    st.session_state.pop("interrupt_type", None)
                st.rerun()
            except Exception as e:
                st.error(f"Pipeline error: {str(e)}")
                traceback.print_exc()
                st.session_state.interrupt_type = "error"
                st.session_state.pipeline_error = str(e)
    with c3:
        if st.button("Reject"):
            decision = {"action": "reject", "notes": notes}
            try:
                for event in graph.stream(Command(resume=decision), config, stream_mode="values"):
                    st.session_state.last_state = event
                state = graph.get_state(config)
                interrupts = []
                for task in state.tasks:
                    for interrupt in task.interrupts:
                        interrupts.append(interrupt.value)
                if interrupts:
                    st.session_state.interrupt_data = interrupts[0]
                    st.session_state.interrupt_type = interrupts[0]["type"]
                else:
                    st.session_state.pop("interrupt_type", None)
                st.rerun()
            except Exception as e:
                st.error(f"Pipeline error: {str(e)}")
                traceback.print_exc()
                st.session_state.interrupt_type = "error"
                st.session_state.pipeline_error = str(e)

# --- Final Output ---
if "last_state" in st.session_state:
    final = st.session_state.last_state
    cards = final.get("final_strategy_cards", [])
    if cards:
        st.header("Final Strategy Cards")
        for i, card in enumerate(cards, 1):
            with st.expander(f"Strategy {i}", expanded=True):
                st.markdown(card)

# --- Error Display ---
if st.session_state.get("interrupt_type") == "error":
    st.error(f"Pipeline failed: {st.session_state.get('pipeline_error', 'Unknown error')}")
    if st.button("Clear Error & Restart"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

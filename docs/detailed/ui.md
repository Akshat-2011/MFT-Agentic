# UI (app.py) — Detailed Documentation

`app.py` is the Streamlit entry point that provides the user interface for the FX Strategy Generation Engine. It handles graph initialization, streaming execution, human gate rendering, and error display.

---

## 1. Architecture

```
Streamlit Session State
    │
    ├── thread_id: uuid (isolated per browser session)
    ├── graph: CompiledStateGraph (built once)
    ├── raw_query: str (user input)
    ├── last_state: dict (latest graph state)
    ├── interrupt_type: str ("gate_1" | "gate_2" | "error")
    ├── interrupt_data: dict (gate payload)
    ├── final_cards: list[str] (rendered strategy cards)
    └── running: bool
```

---

## 2. Initialization

### Graph Compilation
```python
if "graph" not in st.session_state:
    st.session_state.graph = build_graph()
```

- Graph is compiled once per session and cached in session state
- Compilation failures are caught and displayed as `st.error()`
- Failed compilation sets `interrupt_type = "error"`

### Thread ID
```python
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
```

- Unique UUID per browser session
- Passed to LangGraph as `configurable={"thread_id": thread_id}`
- Enables state isolation for future multi-user support

---

## 3. Helper: `_resume_and_check_interrupts(decision)`

**Purpose:** Encapsulates the repeated stream-resume + interrupt-check pattern used by all UI action handlers.

**Before extraction:** This pattern was duplicated across 6+ handlers (~60 lines of try/except boilerplate).

**Implementation:**
```python
def _resume_and_check_interrupts(decision):
    # 1. Resume graph with user decision
    for event in graph.stream(Command(resume=decision), config, stream_mode="values"):
        st.session_state.last_state = event
    
    # 2. Check for next interrupts
    state = graph.get_state(config)
    interrupts = []
    for task in state.tasks:
        for interrupt in task.interrupts:
            interrupts.append(interrupt.value)
    
    # 3. Update session state
    if interrupts:
        st.session_state.interrupt_data = interrupts[0]
        st.session_state.interrupt_type = interrupts[0]["type"]
    else:
        st.session_state.pop("interrupt_type", None)
    
    # 4. Rerender
    st.rerun()
```

**Error handling:** All calls wrapped in try/except:
- `st.error()` displays friendly message
- `traceback.print_exc()` logs full stack trace
- Sets `interrupt_type = "error"` for error display section

---

## 4. Query Input

```python
raw_query = st.text_area(
    "Research Query",
    "I want mean-reversion strategies on EUR/USD during London session...",
    height=80,
)
```

- Default query demonstrates supported features (mean-reversion, pair, session, drawdown, horizon)

---

## 5. Run Pipeline

### Button Handler
```python
if st.button("Run Pipeline"):
    st.session_state.raw_query = raw_query
    for event in graph.stream({"raw_query": raw_query}, config, stream_mode="values"):
        st.session_state.last_state = event
    
    # Check for interrupts (typically gate_1)
    state = graph.get_state(config)
    interrupts = [...]
    if interrupts:
        st.session_state.interrupt_data = interrupts[0]
        st.session_state.interrupt_type = interrupts[0]["type"]
```

**Streaming:** Uses `stream_mode="values"` to receive full state after each node completion.

**Logging:** Logs each event with keys and notable state changes (planner done, research done with hypothesis count).

**Error handling:** Wrapped in try/except with `st.error()` display.

---

## 6. Planner Preview

```python
if "last_state" in st.session_state:
    plan = st.session_state.last_state.get("research_plan")
    if plan:
        with st.expander("Planner Preview", expanded=True):
            st.write(f"**Theme:** {plan.get('theme', 'N/A')}")
            st.write(f"**Pairs:** {', '.join(plan.get('target_pairs', [])) or 'Any'}")
            st.write(f"**Horizon:** {plan.get('preferred_horizon', 'Any')}")
            st.write(f"**Sources:** {', '.join(plan.get('data_sources_needed', []))}")
            st.write(f"**Hypotheses:** {plan.get('num_hypotheses_requested', 3)}")
```

- Displayed after planner completes
- Gives user immediate feedback on query parsing

---

## 7. Human Gate #1 — Hypothesis Selection

### Trigger
```python
if st.session_state.get("interrupt_type") == "gate_1":
```

### Display
For each hypothesis:
- **Data support score** with color coding:
  - Green (`st.success`) if score ≥ 0.5
  - Yellow (`st.warning`) if score ≥ 0.3
  - Red (`st.error`) if score < 0.3
- Title, rationale, pairs, horizon, confidence
- Validation notes (statistical test summary)
- Warning if score < 0.3 ("Weak data support")

### Global Warning
```python
if all(s < 0.3 for s in scores):
    st.error("⚠️ **Warning:** None of these hypotheses have strong data support...")
```

### Selection
```python
selected_idx = st.radio(
    "Select one hypothesis to develop into a strategy:",
    options=range(len(hypotheses)),
    format_func=lambda i: f"Hypothesis #{i+1}: {hypotheses[i]['title']}"
)
```

- **Radio buttons enforce exactly 1 selection**
- Prevents multi-select "approve everything" behavior

### Actions

#### Approve Selected
```python
decision = {"approved_indices": [selected_idx], "notes": notes}
_resume_and_check_interrupts(decision)
```

#### Reject & Redirect
```python
st.session_state.show_redirect_input = True
# Reveals text input for new query
new_query = st.text_input("New Query")
decision = {"reject": "redirect", "new_direction": new_query, "notes": notes}
```

#### Reject & Stop
```python
decision = {"reject": "stop", "notes": notes}
_resume_and_check_interrupts(decision)
```

---

## 8. Human Gate #2 — Strategy Approval

### Trigger
```python
if st.session_state.get("interrupt_type") == "gate_2":
```

### Display
- **Strategy Spec:** `st.json(strategy)` — full JSON spec
- **Backtest Results:** `st.json(results)` — all metrics
- **Critic Verdict:** Exit reason + critique JSON
- **Iteration History:** Attempt 1 → Attempt 2 → Attempt 3 with verdicts

### Actions

#### Approve for Paper Trading
```python
decision = {"action": "approve", "notes": notes}
```
→ Routes to `strategy_card_writer` → `finalize` → displays strategy card

#### Request Modifications
```python
decision = {"action": "modify", "notes": notes}
```
→ Routes back to `strategy_designer` with `human_notes_gate2`

#### Reject
```python
decision = {"action": "reject", "notes": notes}
```
→ Routes to END, pipeline terminates

---

## 9. Final Output

```python
cards = final.get("final_strategy_cards", [])
if cards:
    st.header("Final Strategy Cards")
    for i, card in enumerate(cards, 1):
        with st.expander(f"Strategy {i}", expanded=True):
            st.markdown(card)
```

- Strategy cards rendered as Markdown
- Expandable sections for each card
- Currently produces exactly 1 card in Phase 1

---

## 10. Error Display

```python
if st.session_state.get("interrupt_type") == "error":
    st.error(f"Pipeline failed: {err}")
    if st.button("Clear Error & Restart"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()
```

- Displays error message from exception
- "Clear Error & Restart" wipes all session state and reruns
- Equivalent to a full page refresh

---

## 11. UI Design Decisions

### Why Streamlit?
- Rapid prototyping with pure Python
- Built-in session state management
- Native support for JSON display, markdown, expanders
- Easy deployment (single `streamlit run app.py`)

### Why `stream_mode="values"`?
Returns the full state dict after each node, allowing the UI to display partial progress (planner preview) before the first interrupt.

### Why radio buttons instead of checkboxes for Gate #1?
Forces the PM to make a conviction decision. Multi-select encourages "approving everything to see what works," which wastes compute and dilutes focus.

### Why `_resume_and_check_interrupts` helper?
Eliminates ~60 lines of duplicated stream-resume boilerplate across 6+ action handlers. Centralizes error handling and interrupt detection.

### Why `st.rerun()` after resume?
Streamlit's execution model requires a rerun to re-render the UI based on updated session state. Without `rerun()`, the UI would still show the old interrupt screen.

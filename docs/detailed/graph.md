# Graph Builder — Detailed Documentation

The `graph/` module defines the LangGraph state machine that orchestrates all agents, human gates, and the reflexion loop.

---

## 1. `graph/builder.py` — Main StateGraph

**Primary export:** `build_graph() -> CompiledStateGraph`

### Graph Structure

```
START
  │
  ▼
planner ──► data_router ──► source_parser ──► research
                                                │
                                                ▼
                                    hypothesis_validator
                                                │
                                                ▼
                                          human_gate_1
                                                │
                    ┌───────────────────────────┼───────────────────────────┐
                    │                           │                           │
                    ▼                           ▼                           ▼
               (redirect)                (approve)                      (stop)
                    │                           │                           │
                    ▼                           ▼                           ▼
               research ◄────     prepare_pipeline_data                  END
                                │
                                ▼
                         strategy_designer ──► backtest ──► risk_critic
                                                                │
                                    ┌───────────────────────────┘
                                    │ (FAIL + attempts < 3)
                                    ▼
                              strategy_designer (loop back)
                                    │
                                    │ (PASS / CONDITIONAL / max attempts / stuck)
                                    ▼
                              human_gate_2
                                    │
                    ┌───────────────┼───────────────┐
                    │               │               │
                    ▼               ▼               ▼
               (approve)       (modify)        (reject)
                    │               │               │
                    ▼               ▼               ▼
           strategy_card_writer  strategy_designer  END
                    │
                    ▼
                finalize
                    │
                    ▼
                   END
```

### Node Definitions

#### `planner` → `agents/planner.planner_node`
- **Type:** LLM agent
- **Input:** `raw_query`
- **Output:** `research_plan`

#### `data_router` → `agents/data_router.data_router_node`
- **Type:** Deterministic
- **Input:** `research_plan`
- **Output:** `data_request`

#### `source_parser` → `agents/source_parser.source_parser_node`
- **Type:** Tool agent (parallel I/O)
- **Input:** `research_plan`, `data_request`
- **Output:** `parsed_sources`

#### `research` → `agents/research.research_node`
- **Type:** LLM agent
- **Input:** `research_plan`, `parsed_sources`
- **Output:** `candidate_hypotheses`

#### `hypothesis_validator` → `agents/hypothesis_validator.hypothesis_validator_node`
- **Type:** Deterministic (pandas/numpy)
- **Input:** `candidate_hypotheses`
- **Output:** `candidate_hypotheses` (annotated with scores)

#### `human_gate_1` → Inline interrupt node
- **Type:** Human-in-the-loop (`interrupt()`)
- **Input:** `candidate_hypotheses`, `research_plan`
- **Output:** Depends on user action:
  - **Approve:** `approved_hypothesis_indices`, `human_notes_gate1`, `pipeline_stopped=False`
  - **Redirect:** `raw_query` (new), `approved_hypothesis_indices=[]`, `human_notes_gate1`
  - **Stop:** `approved_hypothesis_indices=[]`, `human_notes_gate1`, `pipeline_stopped=True`

#### `prepare_pipeline_data` → Inline initialization node
- **Type:** Deterministic
- **Input:** `approved_hypothesis_indices`, `candidate_hypotheses`
- **Output:** Initializes all pipeline fields:
  - `hypothesis` (extracted from approved index)
  - `attempt=0`, `strategy_versions=[]`, `critique_history=[]`
  - `current_strategy_spec={}`, `current_backtest_results={}`
  - `backtest_code=""`, `backtest_error=""`
  - `loop_exit_reason=""`, `human_decision_gate2=""`, `human_notes_gate2=""`
  - `strategy_card=""`, `pipeline_results=[]`

#### `strategy_designer` → `agents/strategy_designer.strategy_designer_node`
- **Type:** LLM agent
- **Input:** `hypothesis`, `human_notes_gate1`, `critique_history`, `current_strategy_spec`
- **Output:** `current_strategy_spec`, `strategy_versions`, `attempt`

#### `backtest` → `agents/backtest.backtest_node`
- **Type:** LLM agent + sandbox execution
- **Input:** `current_strategy_spec`
- **Output:** `current_backtest_results`, `backtest_code`, `backtest_error`

#### `risk_critic` → `agents/risk_critic.risk_critic_node`
- **Type:** LLM agent
- **Input:** `current_strategy_spec`, `current_backtest_results`, `attempt`, `backtest_error`, `critique_history`
- **Output:** `critique_history` (appended)

#### `human_gate_2` → Inline interrupt node
- **Type:** Human-in-the-loop (`interrupt()`)
- **Input:** `current_strategy_spec`, `current_backtest_results`, `critique`, `exit_reason`, `iteration_history`
- **Output:** `human_decision_gate2`, `human_notes_gate2`, `loop_exit_reason`

#### `strategy_card_writer` → `agents/strategy_card.strategy_card_node`
- **Type:** LLM agent
- **Input:** All pipeline state
- **Output:** `strategy_card`, `pipeline_results`

#### `finalize` → Inline extraction node
- **Type:** Deterministic
- **Input:** `pipeline_results`
- **Output:** `final_strategy_cards`

### Conditional Edge Routers

#### `route_after_gate1(state) -> str`

```python
def route_after_gate1(state):
    if state.get("pipeline_stopped"):
        return END                      # User chose "Reject & Stop"
    if state.get("approved_hypothesis_indices"):
        return "prepare_pipeline_data"  # User approved a hypothesis
    if state.get("raw_query") != state.get("research_plan", {}).get("theme", ""):
        return "research"               # User chose "Reject & Redirect"
    return END                          # Default fallback
```

**Logic:**
1. Check `pipeline_stopped` first (most explicit)
2. Check for approved indices (approval path)
3. Check if `raw_query` changed (redirect path)
4. Default to END (safety)

#### `should_continue_after_critic(state) -> str`

```python
def should_continue_after_critic(state):
    critique = state["critique_history"][-1] if state["critique_history"] else None
    attempt = state["attempt"]

    if not critique:
        return "human_gate_2"
    if critique["verdict"] in ("PASS", "CONDITIONAL"):
        return "human_gate_2"
    if len(state["critique_history"]) >= 2:
        prev_issues = {i["issue"] for i in state["critique_history"][-2]["specific_issues"]}
        curr_issues = {i["issue"] for i in critique["specific_issues"]}
        if prev_issues == curr_issues and len(curr_issues) > 0:
            return "human_gate_2"  # Stuck loop detected
    if attempt >= 3:
        return "human_gate_2"      # Max attempts reached
    return "strategy_designer"     # FAIL with attempts remaining → retry
```

**Priority order:**
1. No critique → Gate #2 (shouldn't happen, but safe)
2. PASS/CONDITIONAL → Gate #2
3. Stuck loop → Gate #2 (same issues as last time)
4. Max attempts → Gate #2
5. FAIL with attempts remaining → Strategy Designer (retry)

#### `route_after_gate2(state) -> str`

```python
def route_after_gate2(state):
    action = state.get("human_decision_gate2", "")
    if action == "approve":
        return "strategy_card_writer"
    if action == "modify":
        return "strategy_designer"
    return END  # reject or unknown
```

### Checkpointer

```python
checkpointer = MemorySaver()
```

- In-memory state persistence
- Ephemeral — resets on process restart
- Supports `thread_id` for multi-user isolation in future

---

## 2. `graph/subgraph.py` — Pipeline Subgraph (Phase 2)

**Primary export:** `build_pipeline_subgraph() -> CompiledStateGraph`

**Status:** Unused in Phase 1. Preserved for Phase 2 parallel multi-hypothesis execution.

### State (`PipelineState`)
A subset of `StrategyState` containing only pipeline-related fields:
```python
class PipelineState(TypedDict):
    hypothesis: dict
    human_notes_gate1: str
    attempt: int
    strategy_versions: list[dict]
    critique_history: list[dict]
    current_strategy_spec: dict
    current_backtest_results: dict
    backtest_code: str
    backtest_error: str
    loop_exit_reason: str
    human_decision_gate2: str
    human_notes_gate2: str
    strategy_card: str
    pipeline_results: list[dict]
```

### Graph Structure

```
START → strategy_designer → backtest → risk_critic
                                            │
                            ┌───────────────┘ (FAIL + attempts < 3)
                            ▼
                     strategy_designer (loop)
                            │
                            │ (PASS / CONDITIONAL / max / stuck)
                            ▼
                     human_gate_2
                            │
                ┌───────────┼───────────┐
                │           │           │
                ▼           ▼           ▼
           (approve)   (modify)    (reject)
                │           │           │
                ▼           ▼           ▼
      strategy_card_writer strategy_designer END
                │
                ▼
               END
```

### Conditional Edges

Same logic as `graph/builder.py` but scoped to `PipelineState`:
- `should_continue_after_critic` — identical logic
- `human_gate_2` — identical logic
- Gate #2 routing: inline lambda instead of named function

### Future Use (Phase 2)

In Phase 2, the main graph will:
1. Allow multi-select at Gate #1
2. Use `Send` to dispatch multiple hypotheses to parallel `PipelineState` subgraphs
3. Collect all `pipeline_results` via `operator.add`
4. Display multiple strategy cards side-by-side

---

## Graph Design Decisions

### Why inlined pipeline nodes in Phase 1?
All pipeline nodes (designer, backtest, critic, gate_2, card_writer) are directly in the main graph rather than using `subgraph.py`. This is because:
- Phase 1 only runs one hypothesis at a time
- Subgraph isolation adds complexity without benefit for single execution
- Direct edges are easier to debug and trace

### Why `operator.add` on `pipeline_results`?
`pipeline_results: Annotated[list[dict], operator.add]` uses LangGraph's reducer semantics to append rather than overwrite. This supports Phase 2 where multiple parallel pipelines will each append their result to the same list.

### Why `MemorySaver` over `SqliteSaver`?
- Zero setup (no file, no migrations)
- Sufficient for single-user demo
- Phase 2 will migrate to persistent checkpointer for production use

### Why separate `prepare_pipeline_data` node?
Extracting pipeline initialization into its own node keeps `human_gate_1` focused on user interaction logic only. The gate node returns minimal state; `prepare_pipeline_data` handles all the boilerplate of initializing 10+ pipeline fields.

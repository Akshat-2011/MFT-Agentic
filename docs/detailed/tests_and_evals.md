# Tests & Evaluations — Detailed Documentation

The `tests/` and `evals/` directories contain the test suite and prompt evaluation framework for the FX Strategy Generation Engine.

---

## 1. `tests/` — pytest Test Suite

### 1.1 `tests/conftest.py` — Shared Fixtures

Provides shared pytest fixtures:
- `compiled_graph` — Pre-compiled graph instance from `build_graph()`
- `thread_config` — Standard thread configuration dict with `thread_id`

Used by all component tests to avoid repeated graph compilation overhead.

### 1.2 Component Tests

Each agent has a dedicated test file that validates its behavior with live LLM/tool calls or static inputs.

| Test File | Agent Tested | Live Calls | Static Input | Validations |
|---|---|---|---|---|
| `test_planner.py` | Planner | OpenRouter LLM | `raw_query` string | `ResearchPlan` schema, theme/pairs extraction |
| `test_data_router.py` | Data Router | None | `research_plan` dict | `DataRequest` schema, ticker mapping |
| `test_source_parser.py` | Source Parser | Tavily, arXiv, yfinance, FRED, COT | `research_plan` + `data_request` | `parsed_sources` structure, fact count |
| `test_research.py` | Research | OpenRouter LLM | `research_plan` + `parsed_sources` | 3 hypotheses, `Hypothesis` schema |
| `test_hypothesis_validator.py` | Hypothesis Validator | yfinance | Hypothesis dicts | `data_support_score` range, diversity filter |
| `test_strategy_designer.py` | Strategy Designer | OpenRouter LLM | Hypothesis dict | `StrategySpec` schema, backtestable rules |
| `test_backtest.py` | Backtest | OpenRouter LLM + yfinance + sandbox | `StrategySpec` (simple SMA crossover) | `BacktestResults` schema, non-zero metrics |
| `test_risk_critic.py` | Risk Critic | OpenRouter LLM | Spec + results + attempt | `Critique` schema, verdict logic |
| `test_strategy_card.py` | Strategy Card | OpenRouter LLM | Full pipeline state | Markdown output, required sections |
| `test_graph_routing.py` | Graph routing | None | Mock `StrategyState` dicts | Conditional edge routing logic |

### 1.3 Design Decisions

- **Live LLM calls:** Tests use the current default model (`openrouter/owl-alpha`) — free tier
- **Backtest test:** Uses a simple SMA crossover `StrategySpec` for fast sandbox execution
- **Flaky tool calls:** Tavily down, FRED slow → skip with warning, not fail
- **Independent tests:** One failure does not block others
- **Est. cost:** ~$0.05 per full run, ~100s total

### 1.4 Integration Tests

#### `tests/test_integration.py`
- `ResearchPlan` model instantiation
- `PipelineResult` model instantiation
- `Hypothesis` validation
- `StrategySpec` validation
- Backtest sandbox smoke test
- Main graph compilation (`build_graph`)
- Pipeline subgraph compilation (`build_pipeline_subgraph`)

#### `tests/test_pipeline.py`
- End-to-end mock-LLM pipeline tests
- Tests full graph flow with mocked LLM responses

#### `tests/smoke_test.py`
- End-to-end test script (happy path + reject paths)
- Can be run standalone without pytest

#### `tests/run_smoke_tests.py`
- Standalone smoke test runner
- Quick health check without full pytest suite

---

## 2. `evals/` — Prompt Evaluation Framework

### 2.1 Purpose
Evaluate which prompt format (zero-shot, CoT, few-shot) produces the best agent outputs across multiple LLM providers.

### 2.2 Configuration

#### `evals/promptfooconfig.yaml`
```yaml
providers:
  - id: openrouter:inclusionai/ring-2.6-1t:free
  - id: openrouter:google/gemini-2.5-pro
  - id: openrouter:deepseek/deepseek-chat
```

Defines 3 providers via OpenRouter.

#### `evals/strategy_designer_tests.yaml`
- 5 test cases × 3 prompt variants (zero-shot, CoT, few-shot)
- Tests strategy spec generation quality

#### `evals/risk_critic_tests.yaml`
- 5 test cases × 3 prompt variants
- Tests critique accuracy and verdict correctness

### 2.3 Runner

#### `evals/run_evals.py`
```python
# Runs PromptFoo across all combinations
# 3 providers × 2 agents × 3 variants = 30 eval combinations
# Outputs summary table with pass/fail counts
# Returns exit code 0 if all pass, 1 if any fail
```

### 2.4 Running Evaluations

```bash
# Install PromptFoo (requires Node.js)
npm install -g promptfoo

# Run evaluations
cd evals && python run_evals.py
```

### 2.5 Prompt Variants

| Variant | Suffix | Description |
|---|---|---|
| Zero-shot | (no suffix) | Direct instruction |
| Chain-of-Thought | `_cot` | Step-by-step reasoning before output |
| Few-shot | `_fewshot` | 2 examples included in prompt |

**Agents with variants:**
- Strategy Designer: `strategy_designer.txt`, `strategy_designer_cot.txt`, `strategy_designer_fewshot.txt`
- Risk Critic: `risk_critic.txt`, `risk_critic_cot.txt`, `risk_critic_fewshot.txt`

---

## 3. Test Execution

### Run all tests
```bash
pytest tests/ -v
```

### Run specific component test
```bash
pytest tests/test_planner.py -v
pytest tests/test_backtest.py -v
```

### Run smoke tests
```bash
python tests/run_smoke_tests.py
```

### Run prompt evaluations
```bash
cd evals && python run_evals.py
```

---

## 4. Test Coverage Summary

| Component | Unit Tests | Integration Tests | Live Calls |
|---|---|---|---|
| Planner | ✅ | ✅ | ✅ |
| Data Router | ✅ | — | ❌ |
| Source Parser | ✅ | — | ✅ |
| Research | ✅ | — | ✅ |
| Hypothesis Validator | ✅ | — | ✅ (yfinance) |
| Strategy Designer | ✅ | — | ✅ |
| Backtest | ✅ | ✅ | ✅ |
| Risk Critic | ✅ | — | ✅ |
| Strategy Card | ✅ | — | ✅ |
| Graph Builder | — | ✅ | ❌ |
| Graph Routing | ✅ | — | ❌ |
| Full Pipeline | — | ✅ | Mocked |

---

## 5. Future Test Improvements

1. **Mock LLM layer:** Add `tests/conftest.py` fixture for mock LLM to speed up unit tests
2. **Property-based testing:** Use Hypothesis to generate random valid/invalid state dicts for routing tests
3. **Performance benchmarks:** Track execution time per node across versions
4. **Snapshot testing:** Freeze expected strategy card markdown for regression detection
5. **Load testing:** Multi-threaded graph compilation and concurrent pipeline execution

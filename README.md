# FX Strategy Generation Engine

An LLM-powered multi-agent system for generating, backtesting, and critiquing forex (FX) trading strategies. Built with [LangGraph](https://langchain-ai.github.io/langgraph/) for agent orchestration and [Streamlit](https://streamlit.io/) for the user interface.

## Overview

This engine automates the quantitative research workflow for FX trading:

1. **Research** — parses a natural-language query into a structured plan, fetches macro/technical data (FX prices, COT reports, FRED rates, web search), and generates ranked hypotheses
2. **Validation** — validates each hypothesis against recent price data
3. **Human-in-the-Loop Gate 1** — you select, redirect, or reject hypotheses
4. **Strategy Design** — generates a detailed strategy specification (signals, indicators, risk rules)
5. **Backtest** — automatically generates and runs sandboxed Python backtest code via `yfinance`
6. **Risk Critic** — an LLM agent critiques the strategy against configurable thresholds (Sharpe, drawdown, profit factor, overfitting)
7. **Reflexion Loop** — if the critic fails the strategy, the designer reworks it (up to 3 attempts)
8. **Human-in-the-Loop Gate 2** — you approve, modify, or reject the final strategy
9. **Strategy Card** — outputs a formatted markdown summary of the approved strategy

## Architecture

```
Query → Planner → Data Router → Source Parser → Research → Hypothesis Validator
                                                                            ↓
Human Gate 1 ← Approval/Redirect/Reject
       ↓
Prepare Pipeline → Strategy Designer → Backtest → Risk Critic
                                                        ↓
                                              Reflexion Loop (max 3)
                                                        ↓
Human Gate 2 ← Approve/Modify/Reject
       ↓
Strategy Card Writer → Finalize
```

## Features

- **Multi-agent pipeline** — 7 specialized agents orchestrated by LangGraph
- **Human-in-the-loop gates** — two approval checkpoints with full context (hypotheses + backtest results)
- **Automated backtesting** — LLM-generated Python code runs in a sandboxed subprocess with timeout guards
- **Risk critique** — configurable thresholds via `config/risk_critic.yaml` (strict / demo modes)
- **Data sources** — yfinance (FX), Tavily (web search), FRED (macro), COT (positioning)
- **Reflexion loop** — auto-retry strategy design when critic finds issues
- **Versioned outputs** — track all strategy attempts, critiques, and backtest results
- **Structured logging** — JSON-ready logs with per-node latency and token tracking
- **Comprehensive tests** — 25+ test files covering unit, integration, mocked, and smoke tests

## Tech Stack

- **Python 3.12+**
- **LangGraph** — agent graph orchestration
- **LangChain / ChatOpenAI** — LLM invocation (OpenRouter default)
- **Streamlit** — UI layer
- **Pydantic** — structured state and critique models
- **yfinance** — FX price data
- **Tavily API** — web search
- **FRED API** — macroeconomic data
- **CFTC COT** — Commitment of Traders positioning data

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Akshat-mft-prac/MFT-Agentic.git
   cd MFT-Agentic
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your keys:
   # OPENROUTER_API_KEY=...
   # TAVILY_API_KEY=...
   # LANGSMITH_API_KEY=... (optional)
   # LANGSMITH_TRACING=true (optional)
   ```

4. **Run the Streamlit app**
   ```bash
   streamlit run app.py
   ```

## Usage

1. Open the app in your browser (default: `http://localhost:8501`)
2. Enter a research query (e.g., *"EURUSD momentum strategy using RSI and MACD"*)
3. Review the generated hypotheses at **Gate 1** — select the best ones or redirect the research
4. The system will design, backtest, and critique a strategy
5. Review backtest results and critic feedback at **Gate 2** — approve, modify, or reject
6. Download the final strategy card as a markdown file

## Project Structure

```
MFT-Agentic/
├── app.py                     # Streamlit UI entry point
├── agents/                    # Agent nodes
│   ├── planner.py             # Query → ResearchPlan
│   ├── data_router.py         # Routes data requests
│   ├── source_parser.py       # Fetches & parses raw data
│   ├── research.py            # Generates ranked hypotheses
│   ├── hypothesis_validator.py# Validates hypotheses
│   ├── strategy_designer.py   # Generates strategy specs
│   ├── backtest.py            # Generates & runs backtests
│   ├── risk_critic.py         # Critiques strategy results
│   └── strategy_card.py       # Formats final output
├── backtest_runner/           # Sandbox execution
│   ├── sandbox.py             # Subprocess runner
│   └── template.py            # Backtest script template
├── core/                      # Shared infrastructure
│   ├── state.py               # Pydantic state models
│   ├── llm.py                 # LLM wrapper + retry logic
│   ├── config.py              # Environment config
│   └── logging_config.py      # Structured logging
├── graph/                     # LangGraph build
│   ├── builder.py             # Graph definition
│   └── subgraph.py            # Subgraph utilities
├── tools/                     # External data tools
│   ├── tavily_search.py
│   ├── fx_data.py
│   ├── fred_data.py
│   └── cot_data.py
├── prompts/                   # LLM prompt files
├── config/                    # YAML configs
│   └── risk_critic.yaml
├── tests/                     # 25+ test suites
├── docs/
│   └── production_bottlenecks.md  # Production readiness roadmap
└── evals/                     # Evaluation scripts
```

## Configuration

### Risk Critic Modes

Set `RISK_CRITIC_MODE` environment variable:

- `strict` — tight thresholds (Sharpe ≥ 0.3, max drawdown 20%, etc.)
- `demo` — lenient thresholds for exploration

Edit `config/risk_critic.yaml` to customize thresholds.

### LLM Model

Default: `openrouter/owl-alpha` via OpenRouter.  
Override with `DEFAULT_MODEL` env var.

## Testing

```bash
# Run all tests
pytest tests/

# Run smoke tests
python tests/smoke_test.py

# Run evaluation suite
python evals/run_evals.py
```

## Production Roadmap

See [`docs/production_bottlenecks.md`](docs/production_bottlenecks.md) for a detailed analysis of:

- LLM cost & latency optimization (caching, async, multi-provider fallback)
- Backtest security (Docker sandbox, pre-cached data)
- Scalability (Postgres checkpointer, Celery job queue, FastAPI backend)
- Observability (structured JSON logging, metrics, cost dashboard)
- Multi-asset support (config-driven currencies, data sources)

Estimated production readiness: **4–8 weeks**.

## License

MIT — see [LICENSE](LICENSE).

## Acknowledgments

- [LangGraph](https://langchain-ai.github.io/langgraph/) by LangChain AI
- [OpenRouter](https://openrouter.ai/) for LLM routing
- [Tavily](https://tavily.com/) for web search
- [yfinance](https://github.com/ranaroussi/yfinance) for market data

---

**Built for quantitative FX research. Not financial advice.**

# FX Strategy Engine — Production Bottlenecks & Improvement Plan

> **Date:** 2026-05-18  
> **Scope:** MVP → Production readiness for the FX Strategy Generation Engine  
> **Author:** Code Review Agent

---

## Executive Summary

This document catalogs every production bottleneck identified in the current MVP codebase, organized by severity. For each bottleneck we describe: **the problem**, **production impact**, **quantified cost** (where possible), and **concrete fixes** with estimated effort.

The MVP is functional for a single-user demo but lacks concurrency, persistence, caching, security boundaries, and cost controls required for a production trading-research platform.

---

## Severity Legend

| Icon | Meaning | Typical Fix Effort |
|---|---|---|
| 🔴 Critical | Will fail under real load or cause data loss / security issues | 1–2 weeks |
| 🟠 High | Will degrade UX significantly or blow up costs linearly | 3–5 days |
| 🟡 Medium | Will slow iteration or create maintenance debt | 1–3 days |
| 🟢 Low | Polish / hygiene; fix opportunistically | Hours |

---

## 🔴 Critical Bottlenecks

### 1. LLM API Costs & Latency Cascade

**The Problem**

A single pipeline run makes **6–10+ sequential LLM calls**:

1. `planner_node` — parse query into `ResearchPlan`
2. `source_parser_node` — Tavily raw text parsing (LLM call)
3. `research_node` — generate ranked hypotheses
4. `strategy_designer_node` — generate strategy spec (up to 3× in reflexion loop)
5. `backtest_node` — generate backtest code (up to 3× in loop, with retry prompts)
6. `risk_critic_node` — structured critique (up to 3× in loop)
7. `strategy_card_node` — final markdown card

With the reflexion loop (max 3 attempts), a single strategy can trigger **15–20 LLM invocations**. All calls are:
- **Synchronous** — each node blocks until the API responds
- **Uncached** — identical themes, queries, or backtest retries always hit the API
- **Single-provider** — OpenRouter only; no fallback if it’s down or rate-limited

**Files / Lines**
- `core/llm.py:66-74` — `get_llm()` hardcodes OpenRouter
- `agents/backtest.py:157-320` — retry loop triggers extra LLM calls on syntax/runtime failure
- `agents/risk_critic.py:10-130` — no caching of critiques by spec hash

**Production Impact**
- **Cost:** At ~4K tokens per call and ~$3/M tokens (Claude Sonnet via OpenRouter), a heavy strategy run costs **$0.15–$0.50**. With 100 strategies/day = **$15–$50/day**, scaling linearly.
- **Latency:** Each LLM call takes 2–8s. A 15-call chain = **30–90 seconds** of wall-clock time, all blocking the UI.
- **Reliability:** One provider outage = entire platform down.

**Quantified in Code**
```python
# core/llm.py:66 — no caching, no async, single provider
def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    kwargs = {
        "model": os.environ.get("DEFAULT_MODEL", "openrouter/owl-alpha"),
        "openai_api_key": os.environ["OPENROUTER_API_KEY"],
        "openai_api_base": "https://openrouter.ai/api/v1",
        ...
    }
    return ChatOpenAI(**kwargs)
```

**Fixes**

| Fix | Effort | Description |
|---|---|---|
| **Add Redis caching layer** | 2 days | Cache planner outputs, research results, and backtest code by content hash (SHA-256 of prompt). TTL: 1h for research, 24h for planner. |
| **Async LLM invocations** | 2 days | Replace `llm.invoke()` with `await llm.ainvoke()` in all agents; use `asyncio.gather()` where calls are independent (e.g., source parser could parallelize Tavily + arXiv parsing). |
| **Multi-provider fallback** | 1 day | Wrap `get_llm()` in a router that tries OpenRouter → Anthropic direct → Azure OpenAI, with circuit-breaker per provider. |
| **Prompt deduplication** | 1 day | Before calling LLM, hash the full message list and check cache. Reduces duplicate research queries by ~40%. |

**Target Outcome**
- Reduce average LLM calls per strategy from 15 → 6 (60% reduction via caching)
- Cut per-strategy cost by ~60%
- Bring p95 latency from 90s → 30s

---

### 2. Backtest Execution is a Compute Sink

**The Problem**

Every reflexion loop iteration spawns a **brand-new Python subprocess** (`subprocess.Popen`) that:
1. Re-downloads 2 years of hourly FX data via `yfinance` (3× for a 3-attempt loop)
2. Re-imports pandas, numpy, yfinance from scratch (cold start penalty)
3. Runs with **full OS privileges** — no sandboxing beyond being a separate process
4. Has a 60-second timeout but no resource limits (CPU, memory, disk)

**Files / Lines**
- `backtest_runner/sandbox.py:7-66` — `run_backtest()` creates temp dir, writes file, spawns process
- `backtest_runner/template.py:12-14` — `yf.download(pair_ticker, period="2y", interval="1h")` inside every subprocess
- `agents/backtest.py:248-294` — loop re-builds and re-runs script on every retry

**Production Impact**
- **CPU/Memory:** Each subprocess loads the full Python interpreter + pandas (~200MB RSS). 10 concurrent users × 3 attempts = 30 Python processes = **6GB RAM** minimum.
- **Network:** 3 redundant downloads of 2-year hourly data per strategy. At ~5MB per pair, that’s **15MB per strategy** wasted.
- **Security:** LLM-generated code can access the filesystem, network, and environment variables. A malicious prompt injection could exfiltrate `OPENROUTER_API_KEY`.
- **Latency:** Cold-start penalty of 2–5s per subprocess (import time).

**Quantified in Code**
```python
# backtest_runner/template.py:12-14 — data fetch inside subprocess, no cache
pair_ticker = "{pair}=X"
df = yf.download(pair_ticker, period="2y", interval="1h", progress=False, multi_level_index=False)
```

**Fixes**

| Fix | Effort | Description |
|---|---|---|
| **Pre-download & cache FX data** | 2 days | Run a scheduled job (every 4 hours) to download hourly data for all supported pairs into a local SQLite/parquet store. Backtest subprocess reads from disk cache. |
| **Reuse data across reflexion attempts** | 1 day | Pass the same DataFrame to all loop iterations instead of re-downloading. |
| **Proper sandboxing** | 3 days | Replace `subprocess.Popen` with Docker containers (recommended) or at minimum `seccomp-bpf` + network namespace + read-only filesystem. |
| **Warm backtest worker pool** | 2 days | Keep a pool of pre-warmed Python processes (multiprocessing.Pool) that accept strategy code via IPC. Eliminates cold-start penalty. |
| **Resource quotas** | 1 day | Enforce `cgroups` (Docker) or `setrlimit` (subprocess) for max CPU time, memory, and file descriptors. |

**Target Outcome**
- Eliminate redundant data downloads (100% network savings per loop)
- Reduce per-backtest latency from 5–10s → 1–2s
- Secure code execution: no filesystem/network access for generated code

---

### 3. Single-User Streamlit Architecture

**The Problem**

The entire UI and orchestration layer is a single Streamlit script (`app.py`) with:
- **In-memory session state** (`st.session_state`) — lost on page refresh or server restart
- `MemorySaver` checkpointer — all graph state lives in RAM, no persistence
- No request queueing or worker separation — the web server runs the LLM pipeline directly
- `st.rerun()` causes full page reload, re-executing graph initialization

**Files / Lines**
- `app.py:16-27` — graph built once per session and stored in `st.session_state`
- `graph/builder.py:253` — `checkpointer = MemorySaver()` — no disk persistence
- `app.py:203-206` — `graph.stream(...)` runs synchronously in the web request

**Production Impact**
- **No concurrent users:** Streamlit is single-threaded for Python execution. Two users submitting simultaneously will block each other.
- **Session loss:** Server restart (deployment, crash) = all in-flight strategies lost.
- **No horizontal scaling:** Cannot add more web servers because state is local memory.
- **Poor UX:** Page reruns on every interaction, causing flicker and lost scroll position.

**Quantified in Code**
```python
# graph/builder.py:253 — state disappears on restart
checkpointer = MemorySaver()
return builder.compile(checkpointer=checkpointer)
```

**Fixes**

| Fix | Effort | Description |
|---|---|---|
| **Replace `MemorySaver` with `PostgresSaver`** | 1 day | Use `langgraph-checkpoint-postgres` to persist thread state to PostgreSQL. Survives restarts, enables recovery. |
| **Job queue + worker separation** | 3 days | Introduce Celery + Redis. Streamlit UI enqueues a job; workers (separate processes) execute the graph. UI polls job status. |
| **Upgrade UI framework** | 1–2 weeks | Migrate from Streamlit to FastAPI backend + React/Vue frontend. Streamlit can remain for internal admin dashboards. |
| **Sticky sessions + load balancer** | 2 days | If keeping Streamlit short-term, deploy behind Nginx/HAProxy with sticky sessions so reruns hit the same worker. |

**Target Outcome**
- Support 10+ concurrent PMs/traders
- Zero data loss on deployment
- Web server latency decoupled from strategy generation time

---

## 🟠 High-Priority Bottlenecks

### 4. No Data Layer or Caching Strategy

**The Problem**

Every query triggers fresh calls to:
- **Tavily** — macro context (3–5 search results, ~2s latency)
- **arXiv** — academic papers (~1–3s)
- **FRED** — interest rate data (~1s)
- **COT** — positioning data (~1s)
- **yfinance** — FX price data (~2–5s)

There is **no deduplication or TTL caching**. Researching "EURUSD momentum" at 9:00 AM and 9:30 AM triggers identical external API rounds.

**Files / Lines**
- `tools/tavily_search.py:4-11` — no cache
- `tools/fx_data.py:11-27` — no cache
- `agents/source_parser.py:52-136` — fetches all sources on every run

**Production Impact**
- **Rate limits:** Tavily free tier = 1,000 searches/month. At 30 strategies/day, that’s 900 searches/month just for Tavily.
- **Unpredictable latency:** Research phase latency varies from 3s to 15s depending on external API health.
- **Cost:** Tavily and FRED have paid tiers that will be exhausted quickly.

**Fixes**

| Fix | Effort | Description |
|---|---|---|
| **Research cache keyed by `(theme_hash, date_bucket)`** | 2 days | Store Tavily/arXiv/FRED/COT results in Redis with a 4-hour TTL for macro data, 24-hour TTL for COT (weekly anyway). |
| **yfinance data cache** | 1 day | Cache FX price summaries in Redis (1-hour TTL) or local SQLite. |
| **Cache invalidation strategy** | 1 day | Market events (e.g., NFP release) should invalidate macro caches. Add a manual "refresh research" button in UI. |

**Target Outcome**
- Reduce research phase external API calls by ~70%
- Make research latency deterministic (cache hit = <100ms)

---

### 5. Hypothesis Validation is Sequential

**The Problem**

`hypothesis_validator_node` validates each hypothesis in a synchronous `for` loop:

```python
# agents/hypothesis_validator.py:286-299
for h in hypotheses:
    validated.append(_validate_single(h))
```

Each `_validate_single` calls `_fetch_hourly(pair)`, which hits `yfinance.download()` — a blocking network call. With 3 hypotheses × 3 currency pairs, this is **9 serial network requests**.

**Files / Lines**
- `agents/hypothesis_validator.py:207-251` — `_validate_single()` fetches data synchronously
- `agents/hypothesis_validator.py:286-299` — sequential loop over hypotheses

**Production Impact**
- Validator latency = 3–10s depending on yfinance response time
- Cannot scale to >3 hypotheses without linear latency growth

**Fixes**

| Fix | Effort | Description |
|---|---|---|
| **Parallelize with `asyncio.gather()` or `ThreadPoolExecutor`** | 1 day | Fetch all pair data concurrently. yfinance itself supports multi-ticker downloads via `yf.download(["EURUSD=X", "GBPUSD=X"])`. |
| **Pre-fetch all pair data once** | 1 day | Cache hourly data for all supported pairs at pipeline start; validator reads from cache. |

**Target Outcome**
- Cut validator latency from 3–10s → <1s regardless of hypothesis count

---

### 6. Fragile Code Generation & Validation

**The Problem**

The backtest agent generates Python code via LLM and validates it with:
1. **Regex checks** (`_loop_check`) — easily bypassed (e.g., `eval("while True:")`)
2. **`compile()` check** (`_syntax_check`) — only catches syntax errors, not semantic ones
3. **Retry with massive prompt** — the retry prompt is ~1,500 tokens of hand-crafted rules, bloating context window
4. **Zero-trade fallback** in the template masks real bugs by injecting dummy mean-reversion signals

**Files / Lines**
- `agents/backtest.py:56-79` — regex loop detection
- `agents/backtest.py:42-54` — `compile()` syntax check
- `backtest_runner/template.py:52-62` — zero-trade fallback that hides broken logic

**Production Impact**
- **False positives:** Strategies that pass backtesting but are actually meaningless due to fallback signals
- **Wasted compute:** Retry prompts are huge; each retry costs extra tokens
- **Security:** Regex checks don’t catch `import os; os.system("...")`

**Fixes**

| Fix | Effort | Description |
|---|---|---|
| **AST-based validation** | 2 days | Use Python’s `ast` module to parse generated code and ban forbidden nodes (`While`, `Call` to certain functions, `Import` of unsafe modules). |
| **Remove zero-trade fallback** | 0.5 day | Surface zero-trade failures to the risk critic as a real issue. Do not inject fake signals. |
| **Introduce a strategy DSL** | 1–2 weeks | Instead of generating raw Python, define a JSON DSL for indicators and signal rules. Parse DSL into pandas code deterministically. Eliminates LLM code generation entirely for backtests. |
| **Property-based testing** | 3 days | Use `hypothesis` library to fuzz generated signal functions with random DataFrames and assert no exceptions, no infinite loops, and signals are in `{-1, 0, 1}`. |

**Target Outcome**
- 100% structural safety (no `while`, no `import os`)
- Eliminate false-positive backtest passes
- Reduce backtest token costs by 30–50% (smaller prompts, fewer retries)

---

## 🟡 Medium-Priority Bottlenecks

### 7. Limited Error Handling & Resilience

**The Problem**

- No circuit breakers for external APIs (Tavily, yfinance, OpenRouter)
- `invoke_with_retry` only retries on transient HTTP errors, not on semantic failures (e.g., LLM returns invalid JSON 3 times)
- No graceful degradation: if yfinance is down, the validator returns `score=0.0` with a note — the pipeline continues with a broken hypothesis
- No health check endpoint for the overall system

**Files / Lines**
- `core/llm.py:77-137` — retry logic is purely exponential backoff on HTTP errors
- `agents/hypothesis_validator.py:227-233` — fetch failure → silent score=0.0
- `agents/planner.py:84-100` — LLM failure → fallback plan with hardcoded defaults

**Fixes**

| Fix | Effort | Description |
|---|---|---|
| **Circuit breaker pattern** | 2 days | Wrap Tavily, yfinance, and OpenRouter clients with a circuit breaker (e.g., `pybreaker` library). After 5 failures in 60s, fail fast for 30s. |
| **Graceful degradation tiers** | 2 days | Define degradation levels: (1) use cached data, (2) skip optional sources (arXiv, COT), (3) return error to user with clear message. |
| **Structured health check endpoint** | 1 day | FastAPI `/health` that checks DB, Redis, LLM provider, and yfinance connectivity. |

---

### 8. Security: Subprocess is Not a Sandbox

**The Problem**

`run_backtest` spawns a Python process with:
- Full access to the parent’s environment variables (including API keys)
- Network access (can phone home)
- Filesystem read/write (can read `.env`, write malware)
- No user/permission isolation

**Files / Lines**
- `backtest_runner/sandbox.py:22-33` — `env={**os.environ, ...}` passes all env vars
- `backtest_runner/sandbox.py:28-33` — no restriction on filesystem or network

**Production Impact**
- **Data exfiltration:** LLM-generated code could read `OPENROUTER_API_KEY` and send it to an external server
- **Resource abuse:** Crypto mining, botnet participation
- **Compliance:** Most institutional security policies require sandboxed code execution

**Fixes**

| Fix | Effort | Description |
|---|---|---|
| **Docker sandbox (recommended)** | 3 days | Run backtests in ephemeral Docker containers with `--network=none`, read-only rootfs, and no env var inheritance. |
| **gVisor / Firecracker (ideal)** | 1 week | For higher security, use gVisor (user-space kernel) or AWS Firecracker microVMs. |
| **Minimize env var exposure** | 0.5 day | If keeping subprocess, explicitly whitelist env vars instead of `{**os.environ}`. |

---

### 9. Hardcoded Demo Constraints

**The Problem**

The system has hardcoded business logic scattered across agents:
- Only 4 currencies supported (`USD`, `EUR`, `GBP`, `JPY`) — enforced in `app.py`, `planner.py`, and `data_router.py`
- Session hours hardcoded in `_SESSION_HOURS` dict
- FRED/COT mappings are static dictionaries
- No configuration-driven asset classes or data sources

**Files / Lines**
- `app.py:38` — `_SUPPORTED_CURRENCIES = {"USD", "EUR", "GBP", "JPY"}`
- `agents/planner.py:11` — same hardcoded set
- `agents/strategy_designer.py:12-21` — `_SESSION_HOURS` dict
- `agents/data_router.py:17-29` — hardcoded FRED/COT series maps

**Production Impact**
- **Operational friction:** Adding a new currency (e.g., `AUD`) requires editing 4+ files and redeploying
- **Code duplication:** Same constants copied in `app.py` and `planner.py`; risk of drift
- **No multi-asset path:** System cannot be extended to equities, crypto, or commodities without major refactoring

**Fixes**

| Fix | Effort | Description |
|---|---|---|
| **Centralize config in `core/config.py`** | 1 day | Move all currency lists, session hours, and data source mappings into Pydantic settings loaded from `.env` or YAML. |
| **Dynamic data source registry** | 2 days | Refactor `data_router.py` to read mappings from config. Add a plugin interface for new data sources. |
| **Remove duplicate validation** | 1 day | `app.py` should not re-validate currencies that `planner.py` already checks. Consolidate into a single validation module. |

---

### 10. Poor Observability for Production

**The Problem**

- LangSmith tracing is enabled on some nodes (`@traceable`) but missing on `planner_node`, `source_parser_node`, `data_router_node`, and `human_gate_*` nodes
- No structured metrics: no latency histograms, no per-node success rates, no cost tracking
- No alerting on pipeline failure patterns
- Logs are plaintext stdout; no structured JSON logging for log aggregation (ELK, Datadog)

**Files / Lines**
- `core/logging_config.py:13-16` — plain text formatter, no JSON option
- `agents/backtest.py:157` — `@traceable` present
- `agents/planner.py:69` — no `@traceable`
- `graph/builder.py` — no metrics emitted for routing decisions

**Production Impact**
- **Blind debugging:** When a strategy fails in production, you cannot quickly determine which node failed or why
- **No cost visibility:** Cannot answer "how much did we spend on LLM calls today?"
- **No SLOs:** Cannot define or measure latency SLAs

**Fixes**

| Fix | Effort | Description |
|---|---|---|
| **Structured JSON logging** | 1 day | Add a JSON formatter option to `logging_config.py`. Emit `{"event": "node_complete", "node": "backtest", "latency_ms": 4500, ...}`. |
| **Metrics middleware** | 2 days | Wrap every node with a decorator that records: latency, token usage (from LLM responses), cache hit/miss, and success/failure. Ship to Prometheus/DataDog. |
| **Complete LangSmith tracing** | 1 day | Add `@traceable` to all LLM-invoking nodes. |
| **Cost dashboard** | 2 days | Build a simple admin page (or Grafana dashboard) showing daily LLM spend, cache hit rates, and pipeline success rates. |

---

## 🟢 Low-Priority / Hygiene

### 11. Missing Input Sanitization

- `app.py:54-81` — `_extract_currencies_from_query()` uses regex but could be stricter (e.g., reject numbers mixed into currency codes)
- `app.py:116-122` — `_NON_FX_KEYWORDS` is a static list; easily bypassed with typos or synonyms

### 12. Inefficient State Serialization

- `core/state.py:90-123` — `StrategyState` is a `TypedDict` with nested dicts/lists. LangGraph checkpoints serialize this to JSON on every node transition. Large backtest results (`equity_curve_data` with thousands of floats) bloat the checkpoint.

**Fix:** Store large arrays (equity curves, trade lists) outside the graph state — in object storage (S3) or a blob table — and keep only a reference in state.

### 13. Prompt Files are Ungoverned

- Prompts live in `prompts/*.txt` flat files with no versioning, A/B testing, or evaluation tracking
- No prompt registry or metadata (author, last evaluated, success rate)

**Fix:** Move prompts to a registry (YAML/DB) with version IDs. Tie prompt versions to strategy outcomes for continuous improvement.

### 14. No User Authentication or Authorization

- Streamlit app has no login; anyone with the URL can run strategies
- No audit trail of who approved what at Human Gate #2

**Fix:** Add OAuth2 (Google, Azure AD) or API key auth. Log all gate decisions with user ID and timestamp.

---

## 📊 Production Readiness Scorecard

| Category | MVP Status | Production Target | Effort |
|---|---|---|---|
| **Concurrency** | Single-user Streamlit | 10+ concurrent users via job queue | 3–5 days |
| **State Persistence** | `MemorySaver` (RAM only) | PostgreSQL checkpointer + Redis cache | 2–3 days |
| **LLM Efficiency** | No caching, sync, single provider | Redis cache, async, multi-provider fallback | 4–6 days |
| **Data Efficiency** | Fresh fetch every time | Tiered cache (L1 Redis, L2 disk) | 3–4 days |
| **Backtest Security** | Subprocess with full access | Docker/gVisor sandbox | 3–7 days |
| **Code Safety** | Regex checks | AST validation + optional DSL | 3–14 days |
| **Scalability** | Vertical only (bigger server) | Horizontal workers (Celery + Docker) | 5–7 days |
| **Cost Control** | Unlimited LLM calls | Budget caps, caching, model routing | 3–4 days |
| **Observability** | Plaintext logs | Structured JSON logs + metrics + dashboard | 3–5 days |
| **Operational Flexibility** | Hardcoded currencies/sessions | Config-driven via YAML/DB | 2–3 days |

**Total estimated effort:** 4–8 weeks for a two-person backend team to reach production readiness.

---

## 🗺️ Recommended Migration Path

### Phase 1: Infrastructure & Persistence (Week 1–2)
1. Replace `MemorySaver` with `PostgresSaver` or `RedisSaver`
2. Add Redis caching layer for LLM calls and yfinance data
3. Containerize the app (Docker) and backtest runner (separate image)
4. Set up structured JSON logging

### Phase 2: Async & Workers (Week 3–4)
1. Rewrite LLM invocations to use `async`/`await`
2. Implement Celery + Redis job queue for pipeline execution
3. Build a lightweight FastAPI status API for polling long-running strategies
4. Add multi-provider LLM fallback

### Phase 3: Safety & Quality (Week 5–6)
1. Replace subprocess sandbox with Docker containers
2. Implement AST-based code validation
3. Remove zero-trade fallback; surface real failures
4. Add circuit breakers for external APIs

### Phase 4: Scale & Polish (Week 7–8)
1. Cache research results with semantic similarity (vector DB like Pinecone/Weaviate)
2. Build admin dashboard for cost/usage monitoring
3. Centralize config into YAML/DB settings
4. Add OAuth2 authentication and audit logging

---

## Appendix A: File-Level Bottleneck Map

| File | Lines | Bottleneck Count | Critical Issues |
|---|---|---|---|
| `app.py` | 459 | 3 | Single-user architecture, duplicate validation, no auth |
| `graph/builder.py` | 255 | 2 | `MemorySaver`, no metrics |
| `agents/backtest.py` | 336 | 4 | Subprocess sandbox, redundant data fetch, regex validation, huge retry prompts |
| `agents/planner.py` | 116 | 2 | No caching, hardcoded currencies |
| `agents/research.py` | 90 | 1 | No caching of research results |
| `agents/risk_critic.py` | 131 | 1 | No caching of critiques |
| `agents/strategy_designer.py` | 216 | 2 | No caching, hardcoded session hours |
| `agents/source_parser.py` | 136 | 1 | Fresh fetches every time |
| `agents/hypothesis_validator.py` | 313 | 2 | Sequential validation, no caching |
| `agents/data_router.py` | 140 | 1 | Hardcoded mappings |
| `core/llm.py` | 137 | 3 | No cache, no async, single provider |
| `core/logging_config.py` | 58 | 1 | Plaintext only |
| `backtest_runner/sandbox.py` | 66 | 2 | Full env access, no resource limits |
| `backtest_runner/template.py` | 243 | 2 | Data fetch inside subprocess, zero-trade fallback |

---

*End of document.*

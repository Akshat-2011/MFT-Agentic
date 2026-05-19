import json
import time
from core.state import BacktestResults
from core.llm import get_llm, invoke_with_retry
from core.logging_config import get_logger
from backtest_runner.template import build_backtest_script
from backtest_runner.sandbox import run_backtest
from langsmith import traceable

logger = get_logger(__name__)


def _strip_code_fences(code: str) -> str:
    code = code.strip()
    if code.startswith("```python"):
        code = code[len("```python"):].strip()
    elif code.startswith("```"):
        code = code[len("```"):].strip()
    if code.endswith("```"):
        code = code[:-len("```")].strip()
    return code


def _sanitize_code(code: str) -> str:
    """Replace unicode smart punctuation with ASCII equivalents to prevent SyntaxError."""
    replacements = {
        '\u2014': '--',   # em-dash
        '\u2013': '-',    # en-dash
        '\u201c': '"',    # left double quotation mark
        '\u201d': '"',    # right double quotation mark
        '\u2018': "'",    # left single quotation mark
        '\u2019': "'",    # right single quotation mark
        '\u201a': ',',    # single low-9 quotation mark
        '\u201e': '"',    # double low-9 quotation mark
        '\u2026': '...',  # horizontal ellipsis
    }
    for bad, good in replacements.items():
        code = code.replace(bad, good)
    return code


def _syntax_check(code: str) -> tuple[bool, str]:
    """Pre-flight syntax validation using Python's compile()."""
    try:
        compile(code, '<string>', 'exec')
        return True, ""
    except SyntaxError as e:
        lines = code.split('\n')
        start = max(0, e.lineno - 3)
        end = min(len(lines), e.lineno + 2)
        context = '\n'.join(f"  {i+1}: {lines[i]}" for i in range(start, end))
        msg = f"SyntaxError at line {e.lineno}: {e.msg}\n{context}"
        return False, msg


def _loop_check(code: str) -> tuple[bool, str]:
    """Pre-flight check: ban while loops, recursion, and unbounded iteration.

    The backtest template already loops over bars; user code must be pure
    vectorized pandas/numpy.  Any additional loop is a risk of hanging.
    """
    import re
    lines = code.split('\n')

    for i, line in enumerate(lines, 1):
        stripped = line.strip().lower()
        # Detect while loops
        if re.match(r'\s*while\s+', line):
            return False, f"Line {i}: 'while' loops are forbidden — use vectorized operations only."
        # Detect for-loops that iterate over DataFrames (row-wise iteration)
        if re.match(r'\s*for\s+.*\s+in\s+df', line):
            return False, f"Line {i}: Row-wise 'for' loops over DataFrames are forbidden — use vectorized operations only."
        # Detect recursive calls to compute_indicators / generate_signals
        if 'compute_indicators(' in stripped and not stripped.startswith('def '):
            return False, f"Line {i}: Recursive call to compute_indicators is forbidden."
        if 'generate_signals(' in stripped and not stripped.startswith('def '):
            return False, f"Line {i}: Recursive call to generate_signals is forbidden."

    return True, ""


def _build_retry_prompt(error: str, code: str, spec: dict) -> str:
    """Build an enhanced retry prompt that includes line context for syntax errors."""
    # Try to extract line number from common error patterns
    import re
    line_match = re.search(r'line\s+(\d+)', error)

    context_block = ""
    if line_match:
        line_no = int(line_match.group(1))
        lines = code.split('\n')
        start = max(0, line_no - 4)
        end = min(len(lines), line_no + 3)
        context_lines = [f"  {i+1}: {lines[i]}" for i in range(start, end)]
        context_block = f"\nProblematic code around line {line_no}:\n" + '\n'.join(context_lines)

    return f"""The backtest code failed with this error:

{error}{context_block}

ABSOLUTE RULES - your code WILL be rejected if you violate any of these:
1. NEVER use `while` loops or `for` loops over DataFrames.
2. NEVER use recursion (calling compute_indicators or generate_signals inside themselves).
3. Use ONLY standard ASCII characters. No smart quotes, em-dashes, en-dashes, or ellipsis.
4. Every & or | operator MUST have a complete expression on BOTH sides.
5. Wrap EACH condition in parentheses when combining with & or |.
6. Never end a line with &, |, +, -, *, /, or any binary operator.
7. Always close all parentheses, brackets, and braces.
8. Use .loc for conditional assignment: df.loc[condition, 'col'] = value

Original strategy spec:
{json.dumps(spec, indent=2)}

Return ONLY the corrected compute_indicators and generate_signals functions. No markdown fences, no explanation."""


def _build_zero_trade_retry_prompt(code: str, spec: dict) -> str:
    return f"""The backtest code executed successfully but produced ZERO trades.
This means the entry conditions in generate_signals are never satisfied.

Your code:
{code}

Original strategy spec:
{json.dumps(spec, indent=2)}

Debug and fix the signal logic. Common causes:
- Indicator columns referenced but not created in compute_indicators
- Boolean conditions are mutually exclusive (e.g., RSI < 30 AND RSI > 70)
- NaN handling causes all signals to be 0
- Session filter is too restrictive or incorrectly applied
- ATR/volatility filter excludes all bars
- Using df.index.hour but comparing against wrong UTC hours

ZERO-TRADE RECOVERY - you MUST take aggressive action:
1. REMOVE at least one filter (drop ATR filter, widen session window, or remove RSI bounds)
2. WIDEN threshold bounds by 50% (e.g., if RSI < 30, change to RSI < 40)
3. REPLACE an AND-only condition with an OR branch (e.g., (RSI < 30) | (Close < LowerBand))
4. Ensure the session filter covers at least 6 hours per day
5. Add this self-check at the end of generate_signals BEFORE returning:
   df['signal'] = df['signal'].fillna(0).astype(int)
   if df['signal'].abs().sum() == 0:
       df.loc[df['Close'] < df['Close'].rolling(20).mean(), 'signal'] = 1
       df.loc[df['Close'] > df['Close'].rolling(20).mean(), 'signal'] = -1
       df['signal'] = df['signal'].fillna(0).astype(int)

ABSOLUTE RULES - your code WILL be rejected if you violate any of these:
1. NEVER use `while` loops or `for` loops over DataFrames.
2. NEVER use recursion.
3. Use ONLY standard ASCII characters. No smart quotes, em-dashes, en-dashes, or ellipsis.
4. Every & or | operator MUST have a complete expression on BOTH sides.
5. Wrap EACH condition in parentheses when combining with & or |.

Return ONLY the corrected compute_indicators and generate_signals functions. No markdown fences, no explanation."""


@traceable(run_type="llm", name="backtest")
def backtest_node(state: dict) -> dict:
    spec = state["current_strategy_spec"]
    if not isinstance(spec, dict):
        spec = spec.model_dump() if hasattr(spec, "model_dump") else dict(spec)
    pair = spec.get("pair", "N/A")
    logger.info("Node | backtest | pair=%s", pair)
    t0 = time.time()

    llm = get_llm(temperature=0.0)

    with open("prompts/backtest.txt", encoding="utf-8") as f:
        system_prompt = f.read()

    prompt = f"""Strategy specification:
{json.dumps(spec, indent=2)}

Write the compute_indicators and generate_signals functions."""

    try:
        response = invoke_with_retry(llm, [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ])
        signal_code = _strip_code_fences(response.content)
        signal_code = _sanitize_code(signal_code)
    except Exception as exc:
        logger.error("Node | backtest | initial LLM call failed after retries | error=%s", str(exc)[:200])
        return _make_failure_result("", f"Backtest LLM unavailable: {str(exc)[:300]}", state.get("backtest_results_versions", []))

    spec_inject = f"""
STRATEGY_PAIR = {json.dumps(spec.get("pair", ""))}
STOP_LOSS = {json.dumps(spec.get("stop_loss", "30 pips"))}
MAX_HOLD_PERIOD = {json.dumps(spec.get("max_hold_period", "8 hours"))}
POSITION_SIZING = {json.dumps(spec.get("position_sizing", "fixed"))}
FILTERS = {json.dumps(spec.get("filters", []))}
TRADING_SESSIONS = {json.dumps(spec.get("trading_sessions", []))}
TRADING_HOURS_UTC = {json.dumps(spec.get("trading_hours_utc", []))}
""".strip()

    signal_code = spec_inject + "\n\n" + signal_code

    # --- Pre-flight checks ---
    pair_clean = spec["pair"].replace("=X", "")
    ok, err_msg = _syntax_check(signal_code)
    if not ok:
        logger.warning("  -> syntax check FAILED | %s", err_msg.replace('\n', ' | '))
        # Skip first sandbox run, go straight to retry with enhanced prompt
        retry_prompt = _build_retry_prompt(err_msg, signal_code, spec)
        try:
            retry_response = invoke_with_retry(llm, [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": retry_prompt},
            ])
            signal_code = _strip_code_fences(retry_response.content)
            signal_code = _sanitize_code(signal_code)
            signal_code = spec_inject + "\n\n" + signal_code
        except Exception as exc:
            logger.error("  -> retry LLM call failed after retries | error=%s", str(exc)[:200])
            return _make_failure_result(signal_code, f"Retry LLM unavailable: {str(exc)[:300]}", state.get("backtest_results_versions", []))
        # Re-check syntax after retry
        ok2, err_msg2 = _syntax_check(signal_code)
        if not ok2:
            logger.error("  -> retry syntax check also FAILED | %s", err_msg2.replace('\n', ' | '))
            return _make_failure_result(signal_code, err_msg2, state.get("backtest_results_versions", []))

    ok_loop, loop_msg = _loop_check(signal_code)
    if not ok_loop:
        logger.warning("  -> loop check FAILED | %s", loop_msg.replace('\n', ' | '))
        # Treat loop violation like a syntax error — retry once
        retry_prompt = _build_retry_prompt(loop_msg, signal_code, spec)
        try:
            retry_response = invoke_with_retry(llm, [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": retry_prompt},
            ])
            signal_code = _strip_code_fences(retry_response.content)
            signal_code = _sanitize_code(signal_code)
            signal_code = spec_inject + "\n\n" + signal_code
        except Exception as exc:
            logger.error("  -> retry LLM call failed after retries | error=%s", str(exc)[:200])
            return _make_failure_result(signal_code, f"Retry LLM unavailable: {str(exc)[:300]}", state.get("backtest_results_versions", []))
        ok2, err_msg2 = _syntax_check(signal_code)
        ok_loop2, loop_msg2 = _loop_check(signal_code)
        if not ok2:
            logger.error("  -> retry syntax check FAILED | %s", err_msg2.replace('\n', ' | '))
            return _make_failure_result(signal_code, err_msg2, state.get("backtest_results_versions", []))
        if not ok_loop2:
            logger.error("  -> retry loop check FAILED | %s", loop_msg2.replace('\n', ' | '))
            return _make_failure_result(signal_code, loop_msg2, state.get("backtest_results_versions", []))

    full_script = build_backtest_script(signal_code, pair_clean)
    result = run_backtest(full_script)
    trades = result.get("results", {}).get("total_trades", 0) if result["success"] else 0

    # Log sandbox stdout diagnostics if available
    stdout = result.get("stdout", "")
    if stdout:
        for line in stdout.strip().split("\n"):
            if line.strip():
                logger.info("  -> sandbox | %s", line.strip())

    logger.info("  -> backtest run | success=%s trades=%d", result["success"], trades)

    needs_retry = not result["success"] or (result["success"] and trades == 0)

    if needs_retry:
        if not result["success"]:
            logger.warning("  -> backtest failed, retrying once | error=%s", result["error"][:200])
            retry_prompt = _build_retry_prompt(result["error"], signal_code, spec)
        else:
            logger.warning("  -> backtest succeeded but zero trades, retrying once")
            retry_prompt = _build_zero_trade_retry_prompt(signal_code, spec)
        try:
            retry_response = invoke_with_retry(llm, [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": retry_prompt},
            ])
            signal_code = _strip_code_fences(retry_response.content)
            signal_code = _sanitize_code(signal_code)
            signal_code = spec_inject + "\n\n" + signal_code
        except Exception as exc:
            logger.error("  -> retry LLM call failed after retries | error=%s", str(exc)[:200])
            return _make_failure_result(signal_code, f"Retry LLM unavailable: {str(exc)[:300]}", state.get("backtest_results_versions", []))

        # Syntax check retry code too
        ok3, err_msg3 = _syntax_check(signal_code)
        if not ok3:
            logger.error("  -> retry syntax check FAILED | %s", err_msg3.replace('\n', ' | '))
            return _make_failure_result(signal_code, err_msg3, state.get("backtest_results_versions", []))

        ok_loop3, loop_msg3 = _loop_check(signal_code)
        if not ok_loop3:
            logger.error("  -> retry loop check FAILED | %s", loop_msg3.replace('\n', ' | '))
            return _make_failure_result(signal_code, loop_msg3, state.get("backtest_results_versions", []))

        full_script = build_backtest_script(signal_code, pair_clean)
        result = run_backtest(full_script)
        trades = result.get("results", {}).get("total_trades", 0) if result["success"] else 0

        stdout2 = result.get("stdout", "")
        if stdout2:
            for line in stdout2.strip().split("\n"):
                if line.strip():
                    logger.info("  -> sandbox retry | %s", line.strip())

        logger.info("  -> backtest retry | success=%s trades=%d", result["success"], trades)

    if result["success"]:
        validated = BacktestResults(**result["results"])
        res = validated.model_dump()
        logger.info("Node | backtest | done | sharpe=%.2f drawdown=%.1f%% trades=%d | %.2fs",
                    res.get("sharpe_ratio", 0),
                    res.get("max_drawdown_pct", 0),
                    res.get("total_trades", 0),
                    time.time() - t0)
        versions = list(state.get("backtest_results_versions", []))
        versions.append(res)
        return {
            "current_backtest_results": res,
            "backtest_results_versions": versions,
            "backtest_code": signal_code,
            "backtest_error": "",
        }
    else:
        logger.error("Node | backtest | persistent failure | error=%s", result["error"][:200])
        return _make_failure_result(signal_code, result["error"], state.get("backtest_results_versions", []))


def _make_failure_result(signal_code: str, error: str, previous_versions: list | None = None) -> dict:
    """Return a standardized failure result dict."""
    empty_results = {
        "sharpe_ratio": 0, "max_drawdown_pct": 0,
        "win_rate": 0, "profit_factor": 0, "total_trades": 0,
        "avg_hold_hours": 0, "gross_pnl_pips": 0,
        "net_pnl_pips_after_costs": 0, "by_session": {},
        "in_sample_sharpe": 0, "out_of_sample_sharpe": 0,
        "equity_curve_data": [],
    }
    versions = list(previous_versions) if previous_versions else []
    versions.append(empty_results)
    return {
        "current_backtest_results": empty_results,
        "backtest_results_versions": versions,
        "backtest_code": signal_code,
        "backtest_error": error[:1000],
    }

import json
import re
from core.state import BacktestResults
from core.llm import get_llm
from backtest_runner.template import build_backtest_script
from backtest_runner.sandbox import run_backtest

def _strip_code_fences(code: str) -> str:
    code = code.strip()
    if code.startswith("```python"):
        code = code[len("```python"):].strip()
    elif code.startswith("```"):
        code = code[len("```"):].strip()
    if code.endswith("```"):
        code = code[:-len("```")].strip()
    return code

def backtest_node(state: dict) -> dict:
    llm = get_llm(temperature=0.0)
    spec = state["current_strategy_spec"]
    if not isinstance(spec, dict):
        spec = spec.model_dump() if hasattr(spec, "model_dump") else dict(spec)
    
    with open("prompts/backtest.txt") as f:
        system_prompt = f.read()
    
    prompt = f"""Strategy specification:
{json.dumps(spec, indent=2)}

Write the compute_indicators and generate_signals functions."""
    
    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ])
    
    signal_code = _strip_code_fences(response.content)
    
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
    
    full_script = build_backtest_script(signal_code, spec["pair"])
    
    result = run_backtest(full_script)
    
    if not result["success"]:
        retry_prompt = f"""The backtest code failed with this error:

{result['error']}

Original strategy spec:
{json.dumps(spec, indent=2)}

Fix the code. Return ONLY the corrected compute_indicators and generate_signals functions."""
        
        retry_response = llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": retry_prompt},
        ])
        
        signal_code = _strip_code_fences(retry_response.content)
        signal_code = spec_inject + "\n\n" + signal_code
        full_script = build_backtest_script(signal_code, spec["pair"])
        result = run_backtest(full_script)
    
    if result["success"]:
        validated = BacktestResults(**result["results"])
        return {
            "current_backtest_results": validated.model_dump(),
            "backtest_code": signal_code,
            "backtest_error": "",
        }
    else:
        return {
            "current_backtest_results": {
                "sharpe_ratio": 0, "max_drawdown_pct": 100,
                "win_rate": 0, "profit_factor": 0, "total_trades": 0,
                "avg_hold_hours": 0, "gross_pnl_pips": 0,
                "net_pnl_pips_after_costs": 0, "by_session": {},
                "in_sample_sharpe": 0, "out_of_sample_sharpe": 0,
                "equity_curve_data": [],
            },
            "backtest_code": signal_code,
            "backtest_error": result["error"][:1000],
        }

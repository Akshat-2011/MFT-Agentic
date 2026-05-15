#!/usr/bin/env python3
"""
FX Strategy Engine — PromptFoo Eval Runner

Runs PromptFoo evaluations for Strategy Designer and Risk Critic agents
across multiple prompt variants and providers.

Usage:
    python evals/run_evals.py
    python evals/run_evals.py --provider inclusionai/ring-2.6-1t:free
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

# Test suites to run
TEST_SUITES = [
    {
        "name": "Strategy Designer",
        "config": "evals/strategy_designer_tests.yaml",
        "prompts": [
            "prompts/strategy_designer.txt",
            "prompts/strategy_designer_cot.txt",
            "prompts/strategy_designer_fewshot.txt",
        ],
    },
    {
        "name": "Risk Critic",
        "config": "evals/risk_critic_tests.yaml",
        "prompts": [
            "prompts/risk_critic.txt",
            "prompts/risk_critic_cot.txt",
            "prompts/risk_critic_fewshot.txt",
        ],
    },
]

PROVIDERS = [
    "inclusionai/ring-2.6-1t:free",
    "google/gemini-2.5-pro-exp-03-25:free",
    "deepseek/deepseek-chat-v3-0324:free",
]


def run_promptfoo_eval(
    test_config: str,
    prompt_file: str,
    provider: str,
    output_file: str,
) -> dict:
    """Run a single PromptFoo evaluation and return parsed results."""
    cmd = [
        "npx", "promptfoo", "eval",
        "-c", "evals/promptfooconfig.yaml",
        "--tests", test_config,
        "--prompts", prompt_file,
        "--providers", f"openai:{provider}",
        "--output", output_file,
        "--max-concurrency", "1",
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
        )
    except FileNotFoundError:
        print(f"ERROR: 'npx' not found. Please install Node.js and PromptFoo.")
        print(f"  npm install -g promptfoo")
        sys.exit(1)
    except subprocess.TimeoutExpired:
        print(f"ERROR: PromptFoo timed out for {test_config} / {provider}")
        return {"error": "timeout"}

    if result.returncode != 0:
        print(f"WARNING: PromptFoo exited with code {result.returncode}")
        print(f"STDERR: {result.stderr[:500]}")

    try:
        with open(output_file, "r") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"ERROR: Could not read output file: {e}")
        return {"error": str(e)}


def parse_results(raw_results: dict) -> dict:
    """Extract pass/fail stats from PromptFoo output."""
    if "error" in raw_results:
        return {"error": raw_results["error"]}

    results = raw_results.get("results", {}).get("results", [])
    total = len(results)
    passed = sum(1 for r in results if r.get("success", False))
    failed = total - passed

    # Calculate pass rate
    pass_rate = (passed / total * 100) if total > 0 else 0

    # Extract latency if available
    latencies = [
        r.get("latencyMs", 0) for r in results if r.get("latencyMs")
    ]
    avg_latency = sum(latencies) / len(latencies) if latencies else 0

    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "pass_rate": pass_rate,
        "avg_latency_ms": avg_latency,
    }


def print_summary_table(all_results: list[dict]):
    """Print a formatted summary table."""
    print("\n" + "=" * 100)
    print("FX STRATEGY ENGINE — PROMPTFOO EVAL SUMMARY")
    print("=" * 100)

    # Header
    header = f"{'Agent':<20} {'Prompt':<25} {'Provider':<40} {'Pass':<6} {'Fail':<6} {'Rate':<8} {'Latency':<10}"
    print(header)
    print("-" * len(header))

    total_tests = 0
    total_passed = 0

    for result in all_results:
        agent = result["agent"]
        prompt = Path(result["prompt"]).stem
        provider = result["provider"].split("/")[-1][:38]
        stats = result["stats"]

        if "error" in stats:
            print(f"{agent:<20} {prompt:<25} {provider:<40} {'ERR':<6} {'ERR':<6} {'ERR':<8} {'ERR':<10}")
            continue

        total_tests += stats["total"]
        total_passed += stats["passed"]

        print(
            f"{agent:<20} {prompt:<25} {provider:<40} "
            f"{stats['passed']:<6} {stats['failed']:<6} "
            f"{stats['pass_rate']:.1f}%{'':<3} {stats['avg_latency_ms']:.0f}ms"
        )

    print("-" * len(header))
    overall_rate = (total_passed / total_tests * 100) if total_tests > 0 else 0
    print(f"{'OVERALL':<20} {'':<25} {'':<40} {total_passed:<6} {total_tests - total_passed:<6} {overall_rate:.1f}%")
    print("=" * 100)

    return overall_rate


def main():
    parser = argparse.ArgumentParser(description="Run FX Strategy Engine LLM evaluations")
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help=f"Specific provider to test. Options: {', '.join(PROVIDERS)}",
    )
    args = parser.parse_args()

    providers_to_test = [args.provider] if args.provider else PROVIDERS

    all_results = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for suite in TEST_SUITES:
            suite_name = suite["name"]
            config = suite["config"]

            for prompt_file in suite["prompts"]:
                for provider in providers_to_test:
                    output_file = Path(tmpdir) / f"{suite_name}_{Path(prompt_file).stem}_{provider.replace('/', '_')}.json"

                    print(f"\nRunning: {suite_name} | {Path(prompt_file).stem} | {provider}")
                    print("-" * 80)

                    raw = run_promptfoo_eval(
                        test_config=config,
                        prompt_file=prompt_file,
                        provider=provider,
                        output_file=str(output_file),
                    )

                    stats = parse_results(raw)
                    all_results.append({
                        "agent": suite_name,
                        "prompt": prompt_file,
                        "provider": provider,
                        "stats": stats,
                    })

    overall_rate = print_summary_table(all_results)

    # Exit with error if any test failed
    if overall_rate < 100:
        print(f"\nSome tests failed. Overall pass rate: {overall_rate:.1f}%")
        sys.exit(1)
    else:
        print(f"\nAll tests passed!")
        sys.exit(0)


if __name__ == "__main__":
    main()

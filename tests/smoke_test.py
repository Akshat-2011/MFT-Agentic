#!/usr/bin/env python
"""End-to-end smoke test for the FX Strategy Engine pipeline."""

import os
import sys

# Ensure we're in the project root
os.chdir(r"C:\Users\Akshat\Desktop\MFT-Agentic")

from dotenv import load_dotenv
load_dotenv()

from graph.builder import build_graph
from langgraph.types import Command

# Test query
TEST_QUERY = "EURUSD momentum strategy during London session, max 10% drawdown"

print("=" * 60)
print("FX Strategy Engine — End-to-End Smoke Test")
print("=" * 60)
print(f"Query: {TEST_QUERY}")
print()

# Build graph
print("[1/7] Building graph...")
graph = build_graph()
print("      Graph compiled successfully.")

# Thread config
thread_id = "smoke-test-001"
config = {"configurable": {"thread_id": thread_id}}

# Step 1: Run planner + data_router + source_parser + research
print("[2/7] Running pre-pipeline phase (planner -> research)...")
for event in graph.stream({"raw_query": TEST_QUERY}, config, stream_mode="values"):
    pass

# Check for Gate #1 interrupt
state = graph.get_state(config)
interrupts = []
for task in state.tasks:
    for interrupt in task.interrupts:
        interrupts.append(interrupt.value)

if not interrupts:
    print("      ERROR: Expected Gate #1 interrupt, but none found!")
    print(f"      State keys: {list(state.values.keys()) if hasattr(state, 'values') else 'N/A'}")
    sys.exit(1)

gate1_data = interrupts[0]
print(f"      Gate #1 reached. Type: {gate1_data['type']}")
print(f"      Hypotheses generated: {len(gate1_data['hypotheses'])}")

for i, h in enumerate(gate1_data['hypotheses']):
    print(f"        #{i+1}: {h.get('title', 'N/A')} | Pairs: {h.get('currency_pairs', [])} | Confidence: {h.get('confidence', 'N/A')}")

# Step 2: Approve hypothesis #0
print("[3/7] Approving hypothesis #0 at Gate #1...")
decision = {"approved_indices": [0], "notes": "Looks good, proceed."}
for event in graph.stream(Command(resume=decision), config, stream_mode="values"):
    pass

# Check for Gate #2 interrupt
state = graph.get_state(config)
interrupts = []
for task in state.tasks:
    for interrupt in task.interrupts:
        interrupts.append(interrupt.value)

if not interrupts:
    print("      ERROR: Expected Gate #2 interrupt, but none found!")
    print(f"      State keys: {list(state.values.keys()) if hasattr(state, 'values') else 'N/A'}")
    sys.exit(1)

gate2_data = interrupts[0]
print(f"      Gate #2 reached. Type: {gate2_data['type']}")
print(f"      Exit reason: {gate2_data['exit_reason']}")
print(f"      Strategy spec keys: {list(gate2_data['strategy'].keys()) if gate2_data['strategy'] else 'EMPTY'}")
print(f"      Backtest results keys: {list(gate2_data['results'].keys()) if gate2_data['results'] else 'EMPTY'}")

# Step 3: Approve strategy at Gate #2
print("[4/7] Approving strategy at Gate #2...")
decision = {"action": "approve", "notes": "Approved for paper trading."}
for event in graph.stream(Command(resume=decision), config, stream_mode="values"):
    pass

# Check final state
state = graph.get_state(config)
final_state = state.values if hasattr(state, 'values') else {}

print("[5/7] Checking final state...")
print(f"      State keys: {list(final_state.keys())}")

cards = final_state.get("final_strategy_cards", [])
if cards:
    print(f"      Strategy cards produced: {len(cards)}")
    print("[6/7] Strategy card preview (first 500 chars):")
    print("-" * 60)
    print(cards[0][:500])
    print("-" * 60)
else:
    print("      WARNING: No strategy cards in final state!")
    print(f"      pipeline_results: {len(final_state.get('pipeline_results', []))}")

# Step 4: Test Reject & Stop at Gate #1 (separate thread)
print()
print("[7/7] Testing Gate #1 Reject & Stop (separate thread)...")
thread_id_2 = "smoke-test-002"
config_2 = {"configurable": {"thread_id": thread_id_2}}

for event in graph.stream({"raw_query": TEST_QUERY}, config_2, stream_mode="values"):
    pass

state_2 = graph.get_state(config_2)
interrupts_2 = []
for task in state_2.tasks:
    for interrupt in task.interrupts:
        interrupts_2.append(interrupt.value)

if interrupts_2:
    decision = {"reject": "stop", "notes": "Not interested."}
    for event in graph.stream(Command(resume=decision), config_2, stream_mode="values"):
        pass
    
    state_2_final = graph.get_state(config_2)
    final_state_2 = state_2_final.values if hasattr(state_2_final, 'values') else {}
    
    if final_state_2.get("pipeline_stopped"):
        print("      Reject & Stop works correctly. Pipeline stopped.")
    else:
        print("      WARNING: pipeline_stopped not set after Reject & Stop!")
else:
    print("      WARNING: No Gate #1 interrupt found for thread 2!")

print()
print("=" * 60)
print("Smoke test completed!")
print("=" * 60)

"""Unit tests for graph subgraph nodes and routing."""

from unittest.mock import patch

import pytest
from langgraph.graph import END

from graph.subgraph import (
    should_continue_after_critic,
    human_gate_2,
    build_pipeline_subgraph,
)


# ── should_continue_after_critic ──────────────────────────────────

class TestShouldContinueAfterCritic:
    def test_no_critique(self):
        state = {"critique_history": [], "attempt": 0}
        assert should_continue_after_critic(state) == "human_gate_2"

    def test_pass(self):
        state = {
            "critique_history": [{"verdict": "PASS", "specific_issues": []}],
            "attempt": 1,
        }
        assert should_continue_after_critic(state) == "human_gate_2"

    def test_fail_max_attempts(self):
        state = {
            "critique_history": [{"verdict": "FAIL", "specific_issues": [{"issue": "x"}]}],
            "attempt": 3,
        }
        assert should_continue_after_critic(state) == "human_gate_2"

    def test_fail_stuck_loop(self):
        state = {
            "critique_history": [
                {"verdict": "FAIL", "specific_issues": [{"issue": "same"}]},
                {"verdict": "FAIL", "specific_issues": [{"issue": "same"}]},
            ],
            "attempt": 2,
        }
        assert should_continue_after_critic(state) == "human_gate_2"

    def test_fail_retry(self):
        state = {
            "critique_history": [
                {"verdict": "FAIL", "specific_issues": [{"issue": "a"}]},
                {"verdict": "FAIL", "specific_issues": [{"issue": "b"}]},
            ],
            "attempt": 1,
        }
        assert should_continue_after_critic(state) == "strategy_designer"

    def test_stuck_loop_empty_issues(self):
        """Empty issue sets should NOT trigger stuck-loop detection."""
        state = {
            "critique_history": [
                {"verdict": "FAIL", "specific_issues": []},
                {"verdict": "FAIL", "specific_issues": []},
            ],
            "attempt": 1,
        }
        assert should_continue_after_critic(state) == "strategy_designer"


# ── human_gate_2 ──────────────────────────────────────────────────

class TestHumanGate2:
    @patch("graph.subgraph.interrupt")
    def test_pass(self, mock_interrupt):
        mock_interrupt.return_value = {"action": "approve", "notes": ""}
        state = {
            "critique_history": [{"verdict": "PASS", "specific_issues": []}],
            "attempt": 1,
            "strategy_versions": [],
            "current_strategy_spec": {},
            "current_backtest_results": {},
        }
        out = human_gate_2(state)
        assert out["loop_exit_reason"] == "pass"

    @patch("graph.subgraph.interrupt")
    def test_stuck(self, mock_interrupt):
        mock_interrupt.return_value = {"action": "reject", "notes": ""}
        state = {
            "critique_history": [
                {"verdict": "FAIL", "specific_issues": [{"issue": "same"}]},
                {"verdict": "FAIL", "specific_issues": [{"issue": "same"}]},
            ],
            "attempt": 2,
            "strategy_versions": [{}, {}],
            "current_strategy_spec": {},
            "current_backtest_results": {},
        }
        out = human_gate_2(state)
        assert out["loop_exit_reason"] == "stuck"

    @patch("graph.subgraph.interrupt")
    def test_fail(self, mock_interrupt):
        mock_interrupt.return_value = {"action": "reject", "notes": ""}
        state = {
            "critique_history": [{"verdict": "FAIL", "specific_issues": [{"issue": "x"}]}],
            "attempt": 1,
            "strategy_versions": [{}],
            "current_strategy_spec": {},
            "current_backtest_results": {},
        }
        out = human_gate_2(state)
        assert out["loop_exit_reason"] == "fail"

    @patch("graph.subgraph.interrupt")
    def test_max_attempts(self, mock_interrupt):
        mock_interrupt.return_value = {"action": "reject", "notes": ""}
        state = {
            "critique_history": [{"verdict": "FAIL", "specific_issues": [{"issue": "x"}]}],
            "attempt": 3,
            "strategy_versions": [{}, {}, {}],
            "current_strategy_spec": {},
            "current_backtest_results": {},
        }
        out = human_gate_2(state)
        assert out["loop_exit_reason"] == "max_attempts"


# ── Subgraph compilation ──────────────────────────────────────────

class TestSubgraphCompilation:
    def test_subgraph_compiles(self):
        graph = build_pipeline_subgraph()
        assert graph is not None

    def test_subgraph_has_expected_nodes(self):
        graph = build_pipeline_subgraph()
        # CompiledGraph exposes nodes via get_graph().nodes
        nodes = list(graph.get_graph().nodes.keys())
        assert "strategy_designer" in nodes
        assert "backtest" in nodes
        assert "risk_critic" in nodes
        assert "human_gate_2" in nodes
        assert "strategy_card_writer" in nodes

"""Unit tests for graph builder internal nodes and routing."""

from unittest.mock import patch

import pytest
from langgraph.graph import END

from graph.builder import (
    route_after_planner,
    route_after_gate1,
    should_continue_after_critic,
    route_after_gate2,
    human_gate_1,
    prepare_pipeline_data,
    human_gate_2,
    finalize,
)


# ── Routing functions (already covered in test_graph_routing.py,
#    but we include edge-case tests here for completeness) ─────────

class TestRouteAfterPlanner:
    def test_validation_error_returns_end(self):
        state = {"validation_error": "Unsupported currency"}
        assert route_after_planner(state) == END

    def test_no_validation_error_returns_data_router(self):
        state = {"validation_error": ""}
        assert route_after_planner(state) == "data_router"

    def test_missing_validation_error_returns_data_router(self):
        state = {}
        assert route_after_planner(state) == "data_router"


class TestRouteAfterGate1:
    def test_redirect_branch_with_research_plan_none(self):
        state = {
            "pipeline_stopped": False,
            "approved_hypothesis_indices": [],
            "raw_query": "new",
            "research_plan": None,
        }
        assert route_after_gate1(state) == "planner"


class TestShouldContinueAfterCritic:
    def test_stuck_loop_with_empty_issues(self):
        """If prev_issues == curr_issues but both are empty, don't trigger stuck."""
        state = {
            "critique_history": [
                {"verdict": "FAIL", "specific_issues": []},
                {"verdict": "FAIL", "specific_issues": []},
            ],
            "attempt": 1,
        }
        assert should_continue_after_critic(state) == "strategy_designer"


# ── Gate 1 node ───────────────────────────────────────────────────

class TestHumanGate1:
    @patch("graph.builder.interrupt")
    def test_stop(self, mock_interrupt):
        mock_interrupt.return_value = {"reject": "stop", "notes": "nope"}
        state = {
            "candidate_hypotheses": [{"title": "H1"}],
            "research_plan": {"theme": "test"},
        }
        out = human_gate_1(state)
        assert out["pipeline_stopped"] is True
        assert out["approved_hypothesis_indices"] == []
        assert out["human_notes_gate1"] == "nope"

    @patch("graph.builder.interrupt")
    def test_redirect(self, mock_interrupt):
        mock_interrupt.return_value = {
            "reject": "redirect",
            "new_direction": "new query",
            "notes": "try again",
        }
        state = {
            "candidate_hypotheses": [{"title": "H1"}],
            "research_plan": {"theme": "test"},
        }
        out = human_gate_1(state)
        assert out["raw_query"] == "new query"
        assert out["pipeline_stopped"] is False
        assert out["human_notes_gate1"] == "try again"

    @patch("graph.builder.interrupt")
    def test_approve(self, mock_interrupt):
        mock_interrupt.return_value = {"approved_indices": [1], "notes": "go"}
        state = {
            "candidate_hypotheses": [{"title": "H1"}, {"title": "H2"}],
            "research_plan": {"theme": "test"},
        }
        out = human_gate_1(state)
        assert out["approved_hypothesis_indices"] == [1]
        assert out["pipeline_stopped"] is False
        assert out["human_notes_gate1"] == "go"

    @patch("graph.builder.interrupt")
    def test_approve_no_notes(self, mock_interrupt):
        mock_interrupt.return_value = {"approved_indices": [0]}
        state = {
            "candidate_hypotheses": [{"title": "H1"}],
            "research_plan": {"theme": "test"},
        }
        out = human_gate_1(state)
        assert out["human_notes_gate1"] == ""


# ── Prepare pipeline data ─────────────────────────────────────────

class TestPreparePipelineData:
    def test_dict_hypothesis(self):
        state = {
            "approved_hypothesis_indices": [0],
            "candidate_hypotheses": [
                {"title": "Mean Reversion", "currency_pairs": ["EURUSD"]}
            ],
        }
        out = prepare_pipeline_data(state)
        assert out["hypothesis"]["title"] == "Mean Reversion"
        assert out["attempt"] == 0
        assert out["strategy_versions"] == []
        assert out["critique_history"] == []
        assert out["current_strategy_spec"] == {}
        assert out["current_backtest_results"] == {}
        assert out["backtest_results_versions"] == []
        assert out["backtest_code"] == ""
        assert out["backtest_error"] == ""
        assert out["loop_exit_reason"] == ""
        assert out["human_decision_gate2"] == ""
        assert out["human_notes_gate2"] == ""
        assert out["strategy_card"] == ""
        assert out["pipeline_results"] == []

    def test_object_hypothesis(self):
        """If hypothesis is a Pydantic model, getattr should work."""
        class FakeModel:
            title = "Momentum"
            currency_pairs = ["GBPUSD"]

        state = {
            "approved_hypothesis_indices": [0],
            "candidate_hypotheses": [FakeModel()],
        }
        out = prepare_pipeline_data(state)
        assert out["hypothesis"].title == "Momentum"


# ── Gate 2 node ───────────────────────────────────────────────────

class TestHumanGate2:
    @patch("graph.builder.interrupt")
    def test_pass_exit_reason(self, mock_interrupt):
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
        assert out["human_decision_gate2"] == "approve"

    @patch("graph.builder.interrupt")
    def test_conditional_exit_reason(self, mock_interrupt):
        mock_interrupt.return_value = {"action": "approve", "notes": ""}
        state = {
            "critique_history": [{"verdict": "CONDITIONAL", "specific_issues": []}],
            "attempt": 1,
            "strategy_versions": [],
            "current_strategy_spec": {},
            "current_backtest_results": {},
        }
        out = human_gate_2(state)
        assert out["loop_exit_reason"] == "conditional"

    @patch("graph.builder.interrupt")
    def test_max_attempts_exit_reason(self, mock_interrupt):
        mock_interrupt.return_value = {"action": "reject", "notes": ""}
        state = {
            "critique_history": [{"verdict": "FAIL", "specific_issues": [{"issue": "x"}]}],
            "attempt": 3,
            "strategy_versions": [],
            "current_strategy_spec": {},
            "current_backtest_results": {},
        }
        out = human_gate_2(state)
        assert out["loop_exit_reason"] == "max_attempts"

    @patch("graph.builder.interrupt")
    def test_stuck_loop_exit_reason(self, mock_interrupt):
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

    @patch("graph.builder.interrupt")
    def test_fail_exit_reason(self, mock_interrupt):
        mock_interrupt.return_value = {"action": "reject", "notes": ""}
        state = {
            "critique_history": [
                {"verdict": "FAIL", "specific_issues": [{"issue": "a"}]},
            ],
            "attempt": 1,
            "strategy_versions": [{}],
            "current_strategy_spec": {},
            "current_backtest_results": {},
        }
        out = human_gate_2(state)
        assert out["loop_exit_reason"] == "fail"

    @patch("graph.builder.interrupt")
    def test_empty_critique_history(self, mock_interrupt):
        mock_interrupt.return_value = {"action": "approve", "notes": "notes"}
        state = {
            "critique_history": [],
            "attempt": 0,
            "strategy_versions": [],
            "current_strategy_spec": {},
            "current_backtest_results": {},
        }
        out = human_gate_2(state)
        assert out["loop_exit_reason"] == "fail"
        assert out["human_notes_gate2"] == "notes"

    @patch("graph.builder.interrupt")
    def test_approve_with_selected_version_index(self, mock_interrupt):
        mock_interrupt.return_value = {"action": "approve", "notes": "", "selected_version_index": 0}
        state = {
            "critique_history": [
                {"verdict": "PASS", "specific_issues": []},
                {"verdict": "FAIL", "specific_issues": [{"issue": "x"}]},
            ],
            "attempt": 2,
            "strategy_versions": [{"pair": "EURUSD", "ver": 1}, {"pair": "GBPUSD", "ver": 2}],
            "backtest_results_versions": [
                {"sharpe_ratio": 5.0}, {"sharpe_ratio": 1.0}
            ],
            "current_strategy_spec": {"pair": "GBPUSD", "ver": 2},
            "current_backtest_results": {"sharpe_ratio": 1.0},
        }
        out = human_gate_2(state)
        assert out["loop_exit_reason"] == "fail"
        assert out["human_decision_gate2"] == "approve"
        # Should override current with selected version
        assert out["current_strategy_spec"] == {"pair": "EURUSD", "ver": 1}
        assert out["current_backtest_results"] == {"sharpe_ratio": 5.0}

    @patch("graph.builder.interrupt")
    def test_approve_selected_index_out_of_range(self, mock_interrupt):
        mock_interrupt.return_value = {"action": "approve", "notes": "", "selected_version_index": 99}
        state = {
            "critique_history": [{"verdict": "PASS", "specific_issues": []}],
            "attempt": 1,
            "strategy_versions": [{"pair": "EURUSD"}],
            "backtest_results_versions": [{"sharpe_ratio": 5.0}],
            "current_strategy_spec": {"pair": "EURUSD"},
            "current_backtest_results": {"sharpe_ratio": 5.0},
        }
        out = human_gate_2(state)
        # Out-of-range index should be ignored; result dict should NOT override current
        assert "current_strategy_spec" not in out
        assert "current_backtest_results" not in out

    @patch("graph.builder.interrupt")
    def test_modify_ignores_selected_index(self, mock_interrupt):
        mock_interrupt.return_value = {"action": "modify", "notes": "fix it", "selected_version_index": 0}
        state = {
            "critique_history": [{"verdict": "FAIL", "specific_issues": [{"issue": "x"}]}],
            "attempt": 1,
            "strategy_versions": [{"pair": "EURUSD"}],
            "backtest_results_versions": [{"sharpe_ratio": 5.0}],
            "current_strategy_spec": {"pair": "EURUSD"},
            "current_backtest_results": {"sharpe_ratio": 5.0},
        }
        out = human_gate_2(state)
        # Modify should NOT override current spec
        assert "current_strategy_spec" not in out
        assert "current_backtest_results" not in out


# ── Finalize node ─────────────────────────────────────────────────

class TestFinalize:
    def test_extracts_cards(self):
        state = {
            "pipeline_results": [
                {"strategy_card": "# Card 1"},
                {"strategy_card": ""},
                {"strategy_card": "# Card 2"},
            ]
        }
        out = finalize(state)
        assert out["final_strategy_cards"] == ["# Card 1", "# Card 2"]

    def test_empty_pipeline_results(self):
        state = {"pipeline_results": []}
        out = finalize(state)
        assert out["final_strategy_cards"] == []

    def test_missing_pipeline_results(self):
        state = {}
        out = finalize(state)
        assert out["final_strategy_cards"] == []

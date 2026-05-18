import pytest
from langgraph.graph import END

from graph.builder import route_after_gate1, should_continue_after_critic, route_after_gate2


class TestRouteAfterGate1:
    def test_pipeline_stopped_returns_end(self):
        state = {
            "pipeline_stopped": True,
            "approved_hypothesis_indices": [],
            "raw_query": "same",
            "research_plan": {"theme": "same"},
        }
        assert route_after_gate1(state) == END

    def test_approved_hypothesis_returns_prepare_pipeline_data(self):
        state = {
            "pipeline_stopped": False,
            "approved_hypothesis_indices": [0],
            "raw_query": "same",
            "research_plan": {"theme": "same"},
        }
        assert route_after_gate1(state) == "prepare_pipeline_data"

    def test_raw_query_changed_returns_research(self):
        state = {
            "pipeline_stopped": False,
            "approved_hypothesis_indices": [],
            "raw_query": "new direction",
            "research_plan": {"theme": "original theme"},
        }
        assert route_after_gate1(state) == "research"

    def test_default_case_returns_end(self):
        state = {
            "pipeline_stopped": False,
            "approved_hypothesis_indices": [],
            "raw_query": "same",
            "research_plan": {"theme": "same"},
        }
        assert route_after_gate1(state) == END


class TestShouldContinueAfterCritic:
    def test_no_critique_history_returns_human_gate_2(self):
        state = {
            "critique_history": [],
            "attempt": 0,
        }
        assert should_continue_after_critic(state) == "human_gate_2"

    def test_verdict_pass_returns_human_gate_2(self):
        state = {
            "critique_history": [{"verdict": "PASS", "specific_issues": []}],
            "attempt": 1,
        }
        assert should_continue_after_critic(state) == "human_gate_2"

    def test_verdict_fail_different_issues_returns_strategy_designer(self):
        state = {
            "critique_history": [
                {"verdict": "FAIL", "specific_issues": [{"issue": "issue_a"}]},
                {"verdict": "FAIL", "specific_issues": [{"issue": "issue_b"}]},
            ],
            "attempt": 1,
        }
        assert should_continue_after_critic(state) == "strategy_designer"

    def test_verdict_fail_max_attempts_returns_human_gate_2(self):
        state = {
            "critique_history": [
                {"verdict": "FAIL", "specific_issues": [{"issue": "issue_a"}]},
            ],
            "attempt": 3,
        }
        assert should_continue_after_critic(state) == "human_gate_2"

    def test_verdict_fail_stuck_loop_returns_human_gate_2(self):
        state = {
            "critique_history": [
                {"verdict": "FAIL", "specific_issues": [{"issue": "same_issue"}]},
                {"verdict": "FAIL", "specific_issues": [{"issue": "same_issue"}]},
            ],
            "attempt": 2,
        }
        assert should_continue_after_critic(state) == "human_gate_2"

    def test_verdict_fail_stuck_loop_at_max_attempts_returns_human_gate_2(self):
        state = {
            "critique_history": [
                {"verdict": "FAIL", "specific_issues": [{"issue": "same_issue"}]},
                {"verdict": "FAIL", "specific_issues": [{"issue": "same_issue"}]},
                {"verdict": "FAIL", "specific_issues": [{"issue": "same_issue"}]},
            ],
            "attempt": 3,
        }
        assert should_continue_after_critic(state) == "human_gate_2"

    def test_verdict_conditional_returns_human_gate_2(self):
        state = {
            "critique_history": [{"verdict": "CONDITIONAL", "specific_issues": []}],
            "attempt": 1,
        }
        assert should_continue_after_critic(state) == "human_gate_2"


class TestRouteAfterGate2:
    def test_approve_returns_strategy_card_writer(self):
        state = {"human_decision_gate2": "approve"}
        assert route_after_gate2(state) == "strategy_card_writer"

    def test_modify_returns_strategy_designer(self):
        state = {"human_decision_gate2": "modify"}
        assert route_after_gate2(state) == "strategy_designer"

    def test_reject_returns_end(self):
        state = {"human_decision_gate2": "reject"}
        assert route_after_gate2(state) == END

    def test_missing_decision_returns_end(self):
        state = {}
        assert route_after_gate2(state) == END

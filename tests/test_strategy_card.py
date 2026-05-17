"""Tests for the strategy_card agent."""

import pytest

from agents.strategy_card import strategy_card_node


pytestmark = pytest.mark.timeout(60)


def _build_complete_state(
    sample_hypothesis,
    sample_strategy_spec,
    sample_backtest_results,
    sample_critique,
):
    return {
        "hypothesis": sample_hypothesis,
        "current_strategy_spec": sample_strategy_spec,
        "current_backtest_results": sample_backtest_results,
        "critique_history": [sample_critique],
        "strategy_versions": [sample_strategy_spec],
        "human_decision_gate2": "approve",
        "backtest_code": "",
        "backtest_error": "",
        "attempt": 1,
        "loop_exit_reason": "pass",
    }


def test_strategy_card_node_live_complete_state(
    sample_hypothesis,
    sample_strategy_spec,
    sample_backtest_results,
    sample_critique,
):
    state = _build_complete_state(
        sample_hypothesis,
        sample_strategy_spec,
        sample_backtest_results,
        sample_critique,
    )

    try:
        result = strategy_card_node(state)
    except Exception as exc:
        pytest.skip(f"LLM call failed or unavailable: {exc}")

    assert "strategy_card" in result
    card = result["strategy_card"]
    assert isinstance(card, str)
    assert len(card) > 0
    assert card.startswith("#")

    assert "pipeline_results" in result
    pipeline_results = result["pipeline_results"]
    assert isinstance(pipeline_results, list)
    assert len(pipeline_results) > 0

    pr = pipeline_results[0]
    expected_keys = {
        "hypothesis",
        "approved",
        "strategy_spec",
        "backtest_results",
        "critique_history",
        "strategy_card",
    }
    assert expected_keys.issubset(pr.keys())


def test_strategy_card_node_minimal_state(
    sample_hypothesis,
    sample_strategy_spec,
    sample_backtest_results,
):
    state = {
        "hypothesis": sample_hypothesis,
        "current_strategy_spec": sample_strategy_spec,
        "current_backtest_results": sample_backtest_results,
        "critique_history": [],
        "strategy_versions": [],
        "human_decision_gate2": "approve",
        "backtest_code": "",
        "backtest_error": "",
        "attempt": 1,
        "loop_exit_reason": "pass",
    }

    try:
        result = strategy_card_node(state)
    except Exception as exc:
        pytest.skip(f"LLM call failed or unavailable: {exc}")

    assert "strategy_card" in result
    assert isinstance(result["strategy_card"], str)
    assert len(result["strategy_card"]) > 0

    assert "pipeline_results" in result
    assert isinstance(result["pipeline_results"], list)
    assert len(result["pipeline_results"]) > 0


def test_strategy_card_node_markdown_quality(
    sample_hypothesis,
    sample_strategy_spec,
    sample_backtest_results,
    sample_critique,
):
    state = _build_complete_state(
        sample_hypothesis,
        sample_strategy_spec,
        sample_backtest_results,
        sample_critique,
    )

    try:
        result = strategy_card_node(state)
    except Exception as exc:
        pytest.skip(f"LLM call failed or unavailable: {exc}")

    card = result["strategy_card"]
    has_heading = "#" in card
    has_bullet = "-" in card or "*" in card
    has_bold = "**" in card

    assert has_heading or has_bullet or has_bold, (
        "Expected markdown elements (headings, bullets, or bold) in strategy_card"
    )

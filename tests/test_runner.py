"""Unit tests for the autonomous runner, ensembling, and multiple-choice normalization."""

import math
from madoka_forecast.cdf import QuestionScaling, validate_cdf
from madoka_forecast.metaculus import MetaculusClient, MetaculusQuestion, normalize_mc_probs
from madoka_forecast.runner import (
    aggregate_binary,
    extract_json_block,
    forecast_question,
    submit_result,
)


def test_normalize_mc_probs_exact_sum():
    opts = ("A", "B", "C")
    norm = normalize_mc_probs({"A": 0.7, "B": 0.3, "C": 0.0}, opts, floor=0.005)
    assert math.isclose(sum(norm.values()), 1.0, abs_tol=1e-6)
    assert norm["C"] >= 0.005
    assert norm["A"] > norm["B"] > norm["C"]


def test_extract_json_block():
    text = 'Some analysis...\n```json\n{"prob_yes": 0.42, "reasoning_markdown": "ok"}\n```'
    obj = extract_json_block(text)
    assert obj["prob_yes"] == 0.42


def test_aggregate_binary_log_odds():
    # Log-odds average of 0.2 and 0.8 must be 0.5 exactly
    assert math.isclose(aggregate_binary([0.2, 0.8]), 0.5, abs_tol=1e-4)


def test_runner_end_to_end_all_types_dry_run():
    cli = MetaculusClient(token="dummy")

    # 1. Binary 2-pass ensemble
    q_bin = MetaculusQuestion(
        post_id=1, question_id=11, title="Will X happen?", question_type="binary",
        status="open", open_time=None, scheduled_close_time=None, scheduled_resolve_time=None,
        resolution=None, description="desc", resolution_criteria="crit", fine_print="",
        unit="", options=(), scaling=None, project_slug="minibench", nr_forecasters=1,
        community_prediction=None,
    )
    calls = iter([{"prob_yes": 0.3, "reasoning_markdown": "p1"}, {"prob_yes": 0.7, "reasoning_markdown": "p2"}])
    res_b = forecast_question(q_bin, passes=2, reasoner_fn=lambda prompt, model=None: next(calls))
    assert math.isclose(res_b.prob_yes or 0.0, 0.5, abs_tol=1e-4)
    assert submit_result(cli, q_bin, res_b, dry_run=True)["prediction"]["dry_run"] is True

    # 2. Multiple choice
    q_mc = MetaculusQuestion(
        post_id=2, question_id=12, title="Who wins?", question_type="multiple_choice",
        status="open", open_time=None, scheduled_close_time=None, scheduled_resolve_time=None,
        resolution=None, description="desc", resolution_criteria="crit", fine_print="",
        unit="", options=("Alpha", "Beta", "Gamma"), scaling=None, project_slug="minibench",
        nr_forecasters=1, community_prediction=None,
    )
    res_mc = forecast_question(
        q_mc,
        passes=1,
        reasoner_fn=lambda prompt, model=None: {
            "option_probs": {"Alpha": 0.6, "Beta": 0.3, "Gamma": 0.1},
            "reasoning_markdown": "mc ok",
        },
    )
    assert res_mc.option_probs is not None
    assert math.isclose(sum(res_mc.option_probs.values()), 1.0, abs_tol=1e-6)
    assert submit_result(cli, q_mc, res_mc, dry_run=True)["prediction"]["dry_run"] is True

    # 3. Numeric 2-pass CDF ensemble
    sc = QuestionScaling(0.0, 100.0, True, True, 200)
    q_num = MetaculusQuestion(
        post_id=3, question_id=13, title="How many widgets?", question_type="numeric",
        status="open", open_time=None, scheduled_close_time=None, scheduled_resolve_time=None,
        resolution=None, description="desc", resolution_criteria="crit", fine_print="",
        unit="widgets", options=(), scaling=sc, project_slug="minibench",
        nr_forecasters=1, community_prediction=None,
    )
    num_calls = iter([
        {"quantiles": {"0.1": 20, "0.5": 40, "0.9": 60}, "reasoning_markdown": "n1"},
        {"quantiles": {"0.1": 30, "0.5": 50, "0.9": 70}, "reasoning_markdown": "n2"},
    ])
    res_n = forecast_question(q_num, passes=2, reasoner_fn=lambda prompt, model=None: next(num_calls))
    assert res_n.cdf is not None
    assert validate_cdf(res_n.cdf, sc) == []
    assert submit_result(cli, q_num, res_n, dry_run=True)["prediction"]["dry_run"] is True


def test_partial_pass_timeout_graceful_fallback():
    q_bin = MetaculusQuestion(
        post_id=4, question_id=14, title="Will Y happen?", question_type="binary",
        status="open", open_time=None, scheduled_close_time=None, scheduled_resolve_time=None,
        resolution=None, description="desc", resolution_criteria="crit", fine_print="",
        unit="", options=(), scaling=None, project_slug="minibench", nr_forecasters=1,
        community_prediction=None,
    )
    state = {"n": 0}

    def flaky(prompt, model=None):
        state["n"] += 1
        if state["n"] == 1:
            raise TimeoutError("simulated timeout")
        return {"prob_yes": 0.62, "reasoning_markdown": "pass 2 survived"}

    res = forecast_question(q_bin, passes=2, concurrency=2, reasoner_fn=flaky)
    assert res.passes == 1
    assert math.isclose(res.prob_yes or 0.0, 0.62, abs_tol=1e-4)


def test_contract_macro_claims_not_tech_ai():
    from madoka_forecast.contract import build_contract

    q = MetaculusQuestion(
        post_id=47345, question_id=47590,
        title="What will be the advance seasonally adjusted initial unemployment claims figure?",
        question_type="discrete", status="open", open_time=None,
        scheduled_close_time=None, scheduled_resolve_time=None, resolution=None,
        description="Weekly unemployment claims.",
        resolution_criteria="Reported by credible sources (https://www.metaculus.com/faq/#definitions).",
        fine_print="", unit="k claims", options=(), scaling=None,
        project_slug="minibench", nr_forecasters=1, community_prediction=None,
    )
    c = build_contract(q)
    assert "markets_macro" in c.domains
    assert "tech_ai" not in c.domains


def test_malformed_second_pass_is_dropped_and_quantiles_pooled():
    sc = QuestionScaling(0.0, 100.0, True, True, 200)
    q_num = MetaculusQuestion(
        post_id=5, question_id=15, title="Widget count?", question_type="numeric",
        status="open", open_time=None, scheduled_close_time=None, scheduled_resolve_time=None,
        resolution=None, description="desc", resolution_criteria="crit", fine_print="",
        unit="widgets", options=(), scaling=sc, project_slug="minibench",
        nr_forecasters=1, community_prediction=None,
    )
    calls = iter([
        {"quantiles": {"0.05": 10, "0.50": 40, "0.95": 80}, "reasoning_markdown": "good pass"},
        {"quantiles": {"0.05": 50, "0.50": 20, "0.95": 10}, "reasoning_markdown": "inverted bad pass"},
    ])
    res = forecast_question(q_num, passes=2, concurrency=1, reasoner_fn=lambda prompt, model=None: next(calls))
    assert res.passes == 1
    assert res.quantiles == {"0.05": 10.0, "0.5": 40.0, "0.95": 80.0}
    assert res.cdf is not None
    assert validate_cdf(res.cdf, sc) == []

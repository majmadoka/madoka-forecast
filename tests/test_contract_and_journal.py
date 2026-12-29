"""Unit tests for semantic contract routing and shadow forecast journal scoring."""

import tempfile
from pathlib import Path

from madoka_forecast.cdf import QuestionScaling, cdf_from_quantiles
from madoka_forecast.contract import build_contract
from madoka_forecast.journal import (
    ShadowForecast,
    append_shadow_forecast,
    load_shadow_forecasts,
    score_forecast,
)
from madoka_forecast.metaculus import MetaculusQuestion


def test_word_boundary_prevents_false_crypto_match():
    q = MetaculusQuestion(
        post_id=41131,
        question_id=40832,
        title="What will be the highest score achieved on ARC-AGI-2 before 2027?",
        question_type="numeric",
        status="open",
        open_time="2025-12-19T20:00:00Z",
        scheduled_close_time="2026-12-31T00:00:00Z",
        scheduled_resolve_time="2027-01-01T00:00:00Z",
        resolution=None,
        description="Whether any method achieves high ARC-AGI-2 score.",
        resolution_criteria="Resolves via https://arcprize.org/leaderboard",
        fine_print="",
        unit="",
        options=(),
        scaling=QuestionScaling(54.0, 100.0, False, False, 200),
        project_slug="ACX2026",
        nr_forecasters=766,
        community_prediction=None,
    )
    c = build_contract(q)
    assert "crypto" not in c.domains
    assert "tech_ai" in c.domains
    assert "https://arcprize.org/leaderboard" in c.resolution_urls


def test_case_sensitive_who_prevents_false_health_match():
    q = MetaculusQuestion(
        post_id=47236,
        question_id=47482,
        title="Who will win the 2028 US presidential election?",
        question_type="binary",
        status="open",
        open_time=None,
        scheduled_close_time=None,
        scheduled_resolve_time=None,
        resolution=None,
        description="A candidate who wins at least one state outside the two major parties.",
        resolution_criteria="Official certification.",
        fine_print="",
        unit="",
        options=(),
        scaling=None,
        project_slug="bot-testing-area",
        nr_forecasters=10,
        community_prediction=None,
    )
    c = build_contract(q)
    assert "science_health" not in c.domains
    assert c.domains == ("general",)


def test_shadow_journal_roundtrip_and_scoring():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "journal.jsonl"
        scaling = QuestionScaling(30000, 70000, True, True, 200)
        cdf = cdf_from_quantiles({0.1: 45000, 0.5: 49200, 0.9: 54000}, scaling)

        e1 = ShadowForecast(
            logged_at="2026-12-27T05:10:00Z",
            post_id=1001,
            question_id=2001,
            title="Test binary",
            question_type="binary",
            scheduled_resolve_time="2027-01-01T00:00:00Z",
            prob_yes=0.75,
        )
        e2 = ShadowForecast(
            logged_at="2026-12-27T05:10:00Z",
            post_id=1002,
            question_id=2002,
            title="Test numeric",
            question_type="numeric",
            scheduled_resolve_time="2027-01-01T00:00:00Z",
            cdf=cdf,
            scaling={
                "range_min": 30000,
                "range_max": 70000,
                "open_lower_bound": True,
                "open_upper_bound": True,
                "inbound_outcome_count": 200,
            },
        )
        append_shadow_forecast(p, e1)
        append_shadow_forecast(p, e2)
        loaded = load_shadow_forecasts(p)
        assert len(loaded) == 2

        s1 = score_forecast(loaded[0], "yes")
        assert s1["status"] == "resolved"
        assert s1["brier"] == 0.0625
        assert s1["baseline_score"] > 50.0

        s2 = score_forecast(loaded[1], 49500.0)
        assert s2["status"] == "resolved"
        assert s2["log_score"] > 0.0


def _mk_q(post_id: int, title: str, description: str, resolution_criteria: str, qtype: str = "binary") -> MetaculusQuestion:
    return MetaculusQuestion(
        post_id=post_id,
        question_id=post_id + 100,
        title=title,
        question_type=qtype,
        status="open",
        open_time=None,
        scheduled_close_time=None,
        scheduled_resolve_time=None,
        resolution=None,
        description=description,
        resolution_criteria=resolution_criteria,
        fine_print="",
        unit="",
        options=(),
        scaling=None,
        project_slug="minibench",
        nr_forecasters=1,
        community_prediction=None,
    )


def test_core_blob_guards_against_background_weather_and_crypto_false_positives():
    # UK retail footfall whose background mentions winter snow/temperature
    q_retail = _mk_q(
        47357,
        "Will total UK retail footfall in December 2026 fall by at least 4.0% year-on-year?",
        "Analysts note that cold temperature and early snow could dampen high-street footfall.",
        "Resolves via BRC-Sensormatic IQ Footfall Monitor.",
    )
    c_retail = build_contract(q_retail)
    assert "weather" not in c_retail.domains

    # Mining tribunal whose background mentions precipitation runoff
    q_mine = _mk_q(
        47367,
        "Will Los Bronces be under an SMA total-stoppage order authorised by Chile's Second Environmental Tribunal?",
        "Heavy precipitation and snowmelt previously raised environmental monitoring concerns.",
        "Resolves YES if the SMA total-stoppage order remains in force.",
    )
    c_mine = build_contract(q_mine)
    assert "weather" not in c_mine.domains

    # Applied Digital HPC hosting revenue whose background mentions legacy bitcoin mining
    q_apld = _mk_q(
        47358,
        "What HPC Hosting revenue will Applied Digital report for fiscal Q2 2027?",
        "Applied Digital originally operated bitcoin mining data centers before pivoting to AI HPC hosting.",
        "Resolves via Applied Digital's Form 10-Q SEC filing.",
        qtype="numeric",
    )
    c_apld = build_contract(q_apld)
    assert "crypto" not in c_apld.domains


def test_winter_sports_and_defillama_tvl_routing():
    q_ski = _mk_q(
        47382,
        "Which nation will win the women's World Cup downhill in Val di Fassa on 9 January 2027?",
        "FIS Alpine Ski World Cup speed race on snow.",
        "Resolves per official FIS World Cup downhill race results.",
        qtype="multiple_choice",
    )
    c_ski = build_contract(q_ski)
    assert "sports" in c_ski.domains
    assert "weather" not in c_ski.domains

    q_defi = _mk_q(
        47378,
        "What will Stable's total DeFi TVL be on January 7, 2027, according to DefiLlama?",
        "Tracks chain TVL in USD.",
        "Resolves via https://defillama.com/chain/Stable",
        qtype="numeric",
    )
    c_defi = build_contract(q_defi)
    assert "crypto" in c_defi.domains
    assert "defillama_tvl" in c_defi.suggested_tools


def test_defillama_target_extractor_and_quantiles():
    from madoka_forecast.tools.defillama import _summarize_points, extract_defillama_targets

    targets = extract_defillama_targets("Resolves via https://defillama.com/chain/Stable and defillama.com/protocol/aave")
    assert targets == [("chain", "Stable"), ("protocol", "aave")]

    fallback = extract_defillama_targets("What will Stable's total DeFi TVL be according to DefiLlama?")
    assert fallback == [("chain", "Stable")]

    pts = [(f"2026-12-{d:02d}", 400_000_000.0 * (1.0 + 0.01 * ((d % 3) - 1))) for d in range(1, 31)]
    summary = _summarize_points("chain", "Stable", pts)
    qs = summary.horizon_quantiles(10.0)
    assert qs["0.05"] < qs["0.20"] < qs["0.50"] < qs["0.80"] < qs["0.95"]

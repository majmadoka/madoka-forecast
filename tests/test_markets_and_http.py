"""Unit tests for resilient HTTP retries, Yahoo/FRED market priors, and concurrent passes."""

from __future__ import annotations

import math
import ssl
import threading
import urllib.request
from unittest.mock import MagicMock, patch

from madoka_forecast.contract import build_contract
from madoka_forecast.metaculus import MetaculusQuestion
from madoka_forecast.runner import build_research_dossier, forecast_question
from madoka_forecast.tools._http import fetch_json
from madoka_forecast.tools.markets import (
    FredSummary,
    MarketSummary,
    extract_fred_series,
    extract_market_tickers,
    parse_fred_csv,
    parse_yahoo_chart_payload,
)


def test_parse_yahoo_chart_and_horizon_model():
    # Synthetic 65-day series with gentle drift and steady daily swings
    closes = [100.0 * (1.0 + 0.012 * ((i % 2) * 2 - 1) + 0.001 * i) for i in range(65)]
    timestamps = [1790000000 + i * 86400 for i in range(65)]
    payload = {
        "chart": {
            "result": [
                {
                    "meta": {
                        "symbol": "TEST",
                        "shortName": "Test Corp",
                        "currency": "USD",
                        "regularMarketPrice": closes[-1],
                        "fiftyTwoWeekHigh": max(closes) * 1.1,
                        "fiftyTwoWeekLow": min(closes) * 0.9,
                    },
                    "timestamp": timestamps,
                    "indicators": {"quote": [{"close": closes}]},
                }
            ]
        }
    }
    summary = parse_yahoo_chart_payload(payload)
    assert summary.symbol == "TEST"
    assert summary.observations == 65
    assert summary.vol_20d_ann is not None and summary.vol_20d_ann > 0.05
    assert summary.vol_60d_ann is not None and summary.vol_60d_ann > 0.05

    qs = summary.horizon_quantiles(30)
    vals = [qs["0.05"], qs["0.20"], qs["0.50"], qs["0.80"], qs["0.95"]]
    assert vals == sorted(vals) and vals[0] < vals[-1]

    p_hi = summary.prob_above(summary.latest_price * 1.5, 30)
    p_lo = summary.prob_above(summary.latest_price * 0.5, 30)
    assert 0.005 <= p_hi < 0.5 < p_lo <= 0.995


def test_parse_fred_csv_skips_missing():
    csv_text = "\n".join(
        [
            "observation_date,DFF",
            "2026-12-20,.",
            "2026-12-21,4.08",
            "2026-12-22,4.12",
            "2026-12-23,.",
            "2026-12-24,4.15",
        ]
    )
    f = parse_fred_csv("dff", csv_text)
    assert f.series_id == "DFF"
    assert f.latest_date == "2026-12-24"
    assert math.isclose(f.latest_value, 4.15)
    assert f.prev_value == 4.12
    assert math.isclose(f.delta or 0.0, 0.03, abs_tol=1e-6)
    assert f.observations == 3


def test_http_retries_on_ssl_eof():
    attempts = {"n": 0}

    def fake_urlopen(req, timeout=20):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise ssl.SSLEOFError("EOF occurred in violation of protocol")
        resp = MagicMock()
        resp.__enter__.return_value = resp
        resp.read.return_value = b'{"ok": true}'
        resp.headers.items.return_value = [("Content-Type", "application/json")]
        return resp

    with patch.object(urllib.request, "urlopen", side_effect=fake_urlopen):
        with patch("time.sleep", return_value=None):
            data = fetch_json("https://example.com/api", retries=4)
    assert data == {"ok": True}
    assert attempts["n"] == 3


def test_concurrent_passes_preserve_order_and_speedup():
    q_bin = MetaculusQuestion(
        post_id=99,
        question_id=999,
        title="Will Y happen?",
        question_type="binary",
        status="open",
        open_time=None,
        scheduled_close_time=None,
        scheduled_resolve_time=None,
        resolution=None,
        description="desc",
        resolution_criteria="crit",
        fine_print="",
        unit="",
        options=(),
        scaling=None,
        project_slug="minibench",
        nr_forecasters=1,
        community_prediction=None,
    )

    barrier = threading.Barrier(2, timeout=2.0)

    def concurrent_reasoner(prompt: str, model: str | None = None):
        # Proves both passes run simultaneously (sequential execution would time out)
        barrier.wait()
        if "outside-view" in prompt:
            return {"prob_yes": 0.25, "reasoning_markdown": "outside"}
        return {"prob_yes": 0.75, "reasoning_markdown": "inside"}

    with patch("madoka_forecast.runner.search_polymarket_priors", return_value=[]):
        res = forecast_question(q_bin, passes=2, concurrency=2, reasoner_fn=concurrent_reasoner)
    assert math.isclose(res.prob_yes or 0.0, 0.5, abs_tol=1e-4)
    assert "#### Pass 1\noutside" in res.reasoning_markdown
    assert "#### Pass 2\ninside" in res.reasoning_markdown


def test_extract_market_tickers_urls_and_aliases():
    assert extract_market_tickers(
        "Resolves via https://finance.yahoo.com/quote/%5EGSPC/history for S&P 500"
    ) == ["^GSPC"]
    assert extract_market_tickers("Will Nasdaq-100 outperform NVIDIA by March?") == ["^NDX", "NVDA"]
    assert extract_market_tickers("WTI crude oil and Gold spot prices") == ["CL=F", "GC=F"]


def test_dossier_auto_injects_yahoo_market_priors():
    q_mkt = MetaculusQuestion(
        post_id=777,
        question_id=7770,
        title="Will NVDA closing price exceed $200 on Jan 15, 2027?",
        question_type="binary",
        status="open",
        open_time=None,
        scheduled_close_time=None,
        scheduled_resolve_time="2027-01-15T21:00:00Z",
        resolution=None,
        description="Checks NVIDIA closing price on Yahoo Finance.",
        resolution_criteria="Resolves YES if NVDA closes above $200.",
        fine_print="",
        unit="USD",
        options=(),
        scaling=None,
        project_slug="minibench",
        nr_forecasters=10,
        community_prediction=None,
    )
    fake_ms = MarketSummary(
        symbol="NVDA",
        name="NVIDIA Corporation",
        currency="USD",
        latest_date="2026-12-24",
        latest_price=190.5,
        high_52w=212.0,
        low_52w=95.0,
        ret_5d=0.03,
        ret_20d=0.06,
        ret_60d=0.14,
        vol_20d_ann=0.38,
        vol_60d_ann=0.41,
        observations=125,
    )
    contract = build_contract(q_mkt)
    assert "markets_macro" in contract.domains
    assert "market_data_prior" in contract.suggested_tools

    with patch("madoka_forecast.runner.fetch_market_summary", return_value=fake_ms) as mock_fetch:
        with patch("madoka_forecast.runner.search_polymarket_priors", return_value=[]):
            dossier = build_research_dossier(q_mkt, contract)
    mock_fetch.assert_called_once_with("NVDA", timeout=12)
    assert "LIVE MARKET QUANTITATIVE PRIORS (Yahoo Finance v8)" in dossier
    assert "NVDA (NVIDIA Corporation): spot=190.5 USD" in dossier
    assert "q0.50=" in dossier


def test_extract_fred_series_us_and_foreign_guard():
    assert extract_fred_series(
        "What will the December 2026 change in total US nonfarm payrolls be? See https://fred.stlouisfed.org/series/PAYEMS"
    ) == ["PAYEMS"]
    assert extract_fred_series(
        "Advance seasonally adjusted initial unemployment claims for the week ended Dec 26"
    ) == ["ICSA"]
    assert extract_fred_series(
        "Will the U.S. unemployment rate exceed 4.5% according to BLS?"
    ) == ["UNRATE"]
    # Foreign macro questions MUST NOT be polluted with US FRED series
    assert extract_fred_series(
        "In November 2026, will Estonia's unemployment rate be higher than in October?"
    ) == []
    assert extract_fred_series(
        "Will Germany's November 2026 real retail turnover be higher than October?"
    ) == []


def test_parse_fred_csv_computes_rolling_stats():
    csv_text = (
        "observation_date,PAYEMS\n"
        "2026-06-01,159000\n"
        "2026-07-01,158990\n"
        "2026-08-01,159176\n"
        "2026-09-01,159179\n"
        "2026-10-01,159323\n"
        "2026-11-01,159317\n"
    )
    fs = parse_fred_csv("PAYEMS", csv_text)
    assert fs.latest_value == 159317.0
    assert fs.delta == -6.0
    assert len(fs.recent_deltas) == 5
    assert fs.recent_deltas[-1] == ("2026-11-01", -6.0)
    assert math.isclose(fs.delta_mean_6 or 0.0, 63.4, abs_tol=1e-3)
    assert (fs.delta_sd_6 or 0.0) > 85.0
    assert math.isclose(fs.mean_4 or 0.0, (159176 + 159179 + 159323 + 159317) / 4, abs_tol=1e-3)


def test_dossier_auto_injects_fred_macro_priors_and_skips_foreign():
    q_us = MetaculusQuestion(
        post_id=888,
        question_id=8880,
        title="What will the December 2026 change in total US nonfarm payrolls be?",
        question_type="numeric",
        status="open",
        open_time=None,
        scheduled_close_time=None,
        scheduled_resolve_time="2027-01-08T13:30:00Z",
        resolution=None,
        description="Resolves according to BLS Employment Situation.",
        resolution_criteria="Seasonally adjusted total nonfarm payrolls change.",
        fine_print="",
        unit="thousands",
        options=(),
        scaling=None,
        project_slug="minibench",
        nr_forecasters=15,
        community_prediction=None,
    )
    fake_fred = FredSummary(
        series_id="PAYEMS",
        latest_date="2026-11-01",
        latest_value=159317.0,
        prev_date="2026-10-01",
        prev_value=159323.0,
        delta=-6.0,
        pct_change=-0.000038,
        recent=(("2026-10-01", 159323.0), ("2026-11-01", 159317.0)),
        observations=1000,
        mean_4=159248.75,
        recent_deltas=(("2026-10-01", 144.0), ("2026-11-01", -6.0)),
        delta_mean_6=63.4,
        delta_sd_6=94.2,
    )
    c_us = build_contract(q_us)
    with patch("madoka_forecast.runner.fetch_fred_series", return_value=fake_fred) as mock_fred:
        dossier = build_research_dossier(q_us, c_us)
    mock_fred.assert_called_once_with("PAYEMS", timeout=12)
    assert "LIVE MACRO SERIES PRIORS (FRED Official CSV)" in dossier
    assert "FRED PAYEMS: latest=159317 (2026-11-01)" in dossier
    assert "6-obs delta mean=+63.4 (sd=94.2)" in dossier

    q_ee = MetaculusQuestion(
        post_id=889,
        question_id=8890,
        title="In November 2026, will Estonia's unemployment rate be higher than in October?",
        question_type="binary",
        status="open",
        open_time=None,
        scheduled_close_time=None,
        scheduled_resolve_time="2027-01-08T10:00:00Z",
        resolution=None,
        description="Statistics Estonia unemployment series.",
        resolution_criteria="Resolves YES if November > October.",
        fine_print="",
        unit="%",
        options=(),
        scaling=None,
        project_slug="minibench",
        nr_forecasters=10,
        community_prediction=None,
    )
    c_ee = build_contract(q_ee)
    with patch("madoka_forecast.runner.fetch_fred_series") as mock_fred_ee:
        with patch("madoka_forecast.runner.search_polymarket_priors", return_value=[]):
            dossier_ee = build_research_dossier(q_ee, c_ee)
    mock_fred_ee.assert_not_called()
    assert "LIVE MACRO SERIES PRIORS" not in dossier_ee

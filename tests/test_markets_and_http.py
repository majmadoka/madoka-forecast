"""Unit tests for resilient HTTP retries, Yahoo/FRED market priors, and concurrent passes."""

from __future__ import annotations

import math
import ssl
import threading
import urllib.request
from unittest.mock import MagicMock, patch

from madoka_forecast.metaculus import MetaculusQuestion
from madoka_forecast.runner import forecast_question
from madoka_forecast.tools._http import fetch_json
from madoka_forecast.tools.markets import parse_fred_csv, parse_yahoo_chart_payload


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

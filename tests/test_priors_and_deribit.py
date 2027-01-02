"""Offline unit tests for multi-market priors (Polymarket/Kalshi/Manifold) and Deribit auto-expiry."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from unittest.mock import patch

from madoka_forecast.tools.deribit import (
    fetch_nearest_implied_distribution,
    parse_deribit_expiry,
)
from madoka_forecast.tools.kalshi import search_kalshi_priors
from madoka_forecast.tools.manifold import search_manifold_priors
from madoka_forecast.tools.polymarket import extract_search_query, relevance_score


def test_extract_search_query_prioritizes_entities_and_drops_stopwords():
    q = extract_search_query(
        "What will the Federal Reserve interest rate decision be in January 2027?"
    )
    tokens = q.split()
    assert "Federal" in tokens
    assert "Reserve" in tokens
    assert "what" not in [t.lower() for t in tokens]
    assert "january" not in [t.lower() for t in tokens]
    assert "2027" not in tokens

    q2 = extract_search_query("What will the front-month WTI crude oil settlement price be?")
    assert "WTI" in q2.split()
    assert "crude" in q2.lower()
    assert "the" not in [t.lower() for t in q2.split()]


def test_relevance_score_separates_matching_and_irrelevant_markets():
    assert relevance_score("Federal Reserve CPI", "Fed CPI decision in December") >= 0.5
    assert relevance_score("Federal Reserve hike interest rates", "Fed decision in January? Hike 25bps") >= 0.35
    assert relevance_score("Federal Reserve CPI", "Will Elon Musk visit Mars?") == 0.0


def test_kalshi_prior_midpoint_and_noise_filter():
    fake_payload = {
        "current_page": [
            {
                "event_ticker": "KXBTC15M-27JAN02",
                "series_ticker": "KXBTC15M",
                "event_title": "BTC 15 min target",
                "category": "Crypto",
                "total_volume": 900000,
                "markets": [{"ticker": "KXBTC15M-1", "yes_subtitle": "$50k", "yes_bid": 40, "yes_ask": 42, "volume": 5000}],
            },
            {
                "event_ticker": "KXFEDDECISION-27JAN",
                "series_ticker": "KXFEDDECISION",
                "event_title": "Fed decision in January?",
                "series_title": "Fed meeting",
                "category": "Economics",
                "total_volume": 8500000,
                "markets": [
                    {
                        "ticker": "KXFEDDECISION-27JAN-H25",
                        "yes_subtitle": "Hike 25bps",
                        "yes_bid": 90,
                        "yes_ask": 92,
                        "last_price": 89,
                        "volume": 6900000,
                        "close_ts": "2027-01-27T18:59:00Z",
                    },
                    {
                        "ticker": "KXFEDDECISION-27JAN-HOLD",
                        "yes_subtitle": "Hold",
                        "yes_bid": 7,
                        "yes_ask": 9,
                        "last_price": 8,
                        "volume": 1200000,
                        "close_ts": "2027-01-27T18:59:00Z",
                    },
                    {
                        "ticker": "KXFEDDECISION-26DEC-EXPIRED",
                        "yes_subtitle": "Expired Dec",
                        "yes_bid": 98,
                        "yes_ask": 99,
                        "last_price": 99,
                        "volume": 9000000,
                        "close_ts": "2026-12-18T18:59:00Z",
                    },
                ],
            },
        ]
    }
    with patch("madoka_forecast.tools.kalshi.fetch_json", return_value=fake_payload):
        res = search_kalshi_priors(
            "Fed decision",
            limit=3,
            min_relevance=0.25,
            now=datetime(2027, 1, 2, tzinfo=timezone.utc),
        )
    assert len(res) == 1
    assert len(res[0].contracts) == 2
    assert res[0].event_ticker == "KXFEDDECISION-27JAN"
    # Midpoint of 90/92 cents = 0.91
    assert math.isclose(res[0].contracts[0].prob_yes, 0.91, abs_tol=1e-4)
    assert math.isclose(res[0].contracts[1].prob_yes, 0.08, abs_tol=1e-4)


def test_manifold_prior_filters_thin_and_resolved_markets():
    fake_rows = [
        {
            "question": "Will Fed hike rates in January?",
            "outcomeType": "BINARY",
            "probability": 0.88,
            "uniqueBettorCount": 25,
            "totalLiquidity": 240.0,
            "isResolved": False,
            "closeTime": 1801000000000,
            "url": "https://manifold.markets/a/fed-hike",
        },
        {
            "question": "Will Fed hike rates (thin)?",
            "outcomeType": "BINARY",
            "probability": 0.50,
            "uniqueBettorCount": 2,
            "totalLiquidity": 10.0,
            "isResolved": False,
        },
        {
            "question": "Will Fed hike rates (resolved)?",
            "outcomeType": "BINARY",
            "probability": 0.99,
            "uniqueBettorCount": 50,
            "totalLiquidity": 500.0,
            "isResolved": True,
        },
    ]
    with patch("madoka_forecast.tools.manifold.fetch_json", return_value=fake_rows):
        res = search_manifold_priors("Fed hike", limit=3, min_relevance=0.5)
    assert len(res) == 1
    assert res[0].unique_bettors == 25
    assert math.isclose(res[0].prob_yes or 0.0, 0.88, abs_tol=1e-4)


def test_deribit_expiry_parser_and_nearest_selection():
    dt = parse_deribit_expiry("29JAN27")
    assert dt == datetime(2027, 1, 29, 8, 0, tzinfo=timezone.utc)
    assert parse_deribit_expiry("2JAN27") == datetime(2027, 1, 2, 8, 0, tzinfo=timezone.utc)
    assert parse_deribit_expiry("INVALID") is None

    # Synthetic call option chain for two expiries: 9JAN27 and 29JAN27
    def _make_chain(exp: str, spot: float = 50000.0):
        strikes = [40000, 45000, 48000, 50000, 52000, 55000, 60000]
        # Convex decreasing USD call prices matching a sensible bell curve around 50k
        usd_calls = [10200, 5700, 3300, 2000, 1100, 380, 50]
        return [
            {
                "instrument_name": f"BTC-{exp}-{k}-C",
                "mark_price": c / spot,
                "underlying_price": spot,
            }
            for k, c in zip(strikes, usd_calls)
        ]

    payload = {"result": _make_chain("9JAN27") + _make_chain("29JAN27")}
    with patch("madoka_forecast.tools.deribit.fetch_json", return_value=payload):
        dist = fetch_nearest_implied_distribution("BTC", datetime(2027, 1, 25, tzinfo=timezone.utc))
    assert dist.expiry == "29JAN27"
    qs = dist.summary_quantiles()
    assert qs["0.05"] <= qs["0.20"] <= qs["0.50"] <= qs["0.80"] <= qs["0.95"]
    assert 45000 <= qs["0.50"] <= 55000

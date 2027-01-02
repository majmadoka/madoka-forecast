"""Zero-key Kalshi CFTC-regulated prediction market prior fetcher.

Uses Kalshi's public semantic series search endpoint (`api.elections.kalshi.com/v1/search/series`)
to retrieve real-money event probabilities and threshold ladders (CPI, Fed decisions,
S&P 500, weather, sports, politics) without requiring authentication.
"""

from __future__ import annotations

import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timezone

from madoka_forecast.tools._http import fetch_json
from madoka_forecast.tools.polymarket import relevance_score

KALSHI_SEARCH_URL = "https://api.elections.kalshi.com/v1/search/series"


@dataclass(frozen=True)
class KalshiContract:
    ticker: str
    label: str
    prob_yes: float
    yes_bid: float | None
    yes_ask: float | None
    volume: int
    close_ts: str


@dataclass(frozen=True)
class KalshiPrior:
    event_ticker: str
    event_title: str
    category: str
    total_volume: int
    contracts: tuple[KalshiContract, ...]
    relevance: float = 0.0


def _kalshi_price_prob(m: dict) -> tuple[float | None, float | None, float | None]:
    """Compute midpoint probability from Kalshi cent quotes (0..100) or dollar strings."""

    def _to_prob(cents_key: str, dollars_key: str) -> float | None:
        v = m.get(cents_key)
        if isinstance(v, (int, float)) and 0 <= float(v) <= 100:
            return float(v) / 100.0
        dv = m.get(dollars_key)
        if dv is not None:
            try:
                p = float(dv)
                if 0.0 <= p <= 1.0:
                    return p
            except (TypeError, ValueError):
                pass
        return None

    bid = _to_prob("yes_bid", "yes_bid_dollars")
    ask = _to_prob("yes_ask", "yes_ask_dollars")
    last = _to_prob("last_price", "last_price_dollars")

    # Prefer tight bid-ask midpoint when live two-sided book exists
    if bid is not None and ask is not None and 0.0 < bid <= ask < 1.0 and (ask - bid) <= 0.25:
        return round(0.5 * (bid + ask), 4), round(bid, 4), round(ask, 4)
    if last is not None and 0.0 < last < 1.0:
        return round(last, 4), bid, ask
    if bid is not None and ask is not None and 0.0 <= bid <= ask <= 1.0 and (bid > 0 or ask < 1):
        return round(0.5 * (bid + ask), 4), round(bid, 4), round(ask, 4)
    return None, bid, ask


def _is_ultra_short_noise(series_ticker: str, title: str, query: str) -> bool:
    """Filter out 15-minute / hourly micro-options unless the query explicitly asks for them."""
    q_low = query.lower()
    if any(k in q_low for k in ("15 min", "15-min", "hourly", "minute")):
        return False
    s_up = series_ticker.upper()
    t_low = title.lower()
    return ("15M" in s_up) or ("15 min" in t_low)


def _is_expired(close_ts: str, now_utc: datetime) -> bool:
    if not close_ts:
        return False
    try:
        dt = datetime.fromisoformat(close_ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt <= now_utc
    except ValueError:
        return False


def search_kalshi_priors(
    query: str,
    *,
    limit: int = 3,
    max_contracts_per_event: int = 6,
    min_volume: int = 100,
    min_relevance: float = 0.0,
    timeout: int = 12,
    now: datetime | None = None,
) -> list[KalshiPrior]:
    """Search active Kalshi markets using public semantic + keyword series search."""
    q_str = query.strip()
    if not q_str:
        return []
    now_utc = now or datetime.now(timezone.utc)
    qs = urllib.parse.urlencode(
        {
            "query": q_str,
            "embedding_search": "true",
            "order_by": "trending",
            "page_size": max(limit * 3, 8),
        }
    )
    try:
        data = fetch_json(f"{KALSHI_SEARCH_URL}?{qs}", timeout=timeout, retries=3)
    except Exception:
        return []

    out: list[KalshiPrior] = []
    for item in data.get("current_page") or []:
        ev_ticker = str(item.get("event_ticker") or "")
        series_ticker = str(item.get("series_ticker") or "")
        ev_title = str(item.get("event_title") or item.get("series_title") or "")
        category = str(item.get("category") or "")
        total_vol = int(item.get("total_volume") or 0)
        if not ev_title or total_vol < min_volume:
            continue
        if _is_ultra_short_noise(series_ticker, ev_title, q_str):
            continue

        raw_mkts = item.get("markets") or []
        contracts: list[KalshiContract] = []
        for m in raw_mkts:
            close_ts = str(m.get("close_ts") or m.get("close_time") or "")
            if _is_expired(close_ts, now_utc):
                continue
            prob, bid, ask = _kalshi_price_prob(m)
            if prob is None:
                continue
            label = str(m.get("yes_subtitle") or m.get("subtitle") or m.get("title") or m.get("ticker") or "")
            vol = int(m.get("volume") or 0)
            contracts.append(
                KalshiContract(
                    ticker=str(m.get("ticker") or ""),
                    label=label,
                    prob_yes=prob,
                    yes_bid=bid,
                    yes_ask=ask,
                    volume=vol,
                    close_ts=close_ts,
                )
            )
        if not contracts:
            continue
        contracts.sort(key=lambda c: c.volume, reverse=True)
        top_contracts = tuple(contracts[:max_contracts_per_event])
        contract_text = " ".join(c.label for c in top_contracts)
        rel = relevance_score(q_str, f"{ev_title} {item.get('series_title') or ''} {contract_text}")
        if rel < min_relevance:
            continue
        out.append(
            KalshiPrior(
                event_ticker=ev_ticker,
                event_title=ev_title,
                category=category,
                total_volume=total_vol,
                contracts=top_contracts,
                relevance=round(rel, 3),
            )
        )

    out.sort(key=lambda p: (p.relevance, p.total_volume), reverse=True)
    return out[:limit]

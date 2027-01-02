"""Zero-key Manifold Markets cross-market prior fetcher.

Queries Manifold's public v0 search API with strict liquidity and unique-bettor
quality filters to surface high-signal tech, AI, science, and long-tail priors.
"""

from __future__ import annotations

import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timezone

from madoka_forecast.tools._http import fetch_json
from madoka_forecast.tools.polymarket import relevance_score

MANIFOLD_SEARCH_URL = "https://api.manifold.markets/v0/search-markets"


@dataclass(frozen=True)
class ManifoldPrior:
    question: str
    outcome_type: str
    prob_yes: float | None
    unique_bettors: int
    liquidity: float
    close_date: str
    url: str
    relevance: float = 0.0


def _ms_to_iso_date(ms: object) -> str:
    if not isinstance(ms, (int, float)) or ms <= 0:
        return ""
    try:
        return datetime.fromtimestamp(float(ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d")
    except (OverflowError, OSError, ValueError):
        return ""


def search_manifold_priors(
    query: str,
    *,
    limit: int = 3,
    min_bettors: int = 5,
    min_liquidity: float = 25.0,
    min_relevance: float = 0.0,
    timeout: int = 12,
) -> list[ManifoldPrior]:
    """Search active Manifold Markets filtered by liquidity, trader count, and relevance."""
    q_str = query.strip()
    if not q_str:
        return []
    qs = urllib.parse.urlencode(
        {
            "term": q_str,
            "filter": "open",
            "sort": "liquidity",
            "limit": max(limit * 4, 12),
        }
    )
    try:
        rows = fetch_json(f"{MANIFOLD_SEARCH_URL}?{qs}", timeout=timeout, retries=3)
    except Exception:
        return []
    if not isinstance(rows, list):
        return []

    out: list[ManifoldPrior] = []
    for m in rows:
        if not isinstance(m, dict):
            continue
        if m.get("isResolved"):
            continue
        otype = str(m.get("outcomeType") or "")
        if otype != "BINARY":
            continue
        prob = m.get("probability")
        if not isinstance(prob, (int, float)):
            continue
        bettors = int(m.get("uniqueBettorCount") or 0)
        liq = float(m.get("totalLiquidity") or 0.0)
        if bettors < min_bettors or liq < min_liquidity:
            continue
        q_text = str(m.get("question") or "").strip()
        if not q_text:
            continue
        rel = relevance_score(q_str, q_text)
        if rel < min_relevance:
            continue
        out.append(
            ManifoldPrior(
                question=q_text,
                outcome_type=otype,
                prob_yes=round(float(prob), 4),
                unique_bettors=bettors,
                liquidity=round(liq, 1),
                close_date=_ms_to_iso_date(m.get("closeTime")),
                url=str(m.get("url") or ""),
                relevance=round(rel, 3),
            )
        )

    out.sort(key=lambda p: (p.relevance, p.unique_bettors, p.liquidity), reverse=True)
    return out[:limit]

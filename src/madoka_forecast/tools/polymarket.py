"""Zero-key Polymarket Gamma API cross-market prior fetcher."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass

GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/public-search"


@dataclass(frozen=True)
class MarketPrior:
    question: str
    outcomes: tuple[str, ...]
    prices: tuple[float, ...]
    volume_usd: float
    end_date: str
    slug: str


def search_polymarket_priors(query: str, *, limit: int = 5, timeout: int = 12) -> list[MarketPrior]:
    """Search active Polymarket markets for cross-market probability priors."""
    qs = urllib.parse.urlencode({"q": query, "limit_per_type": limit})
    req = urllib.request.Request(
        f"{GAMMA_EVENTS_URL}?{qs}",
        headers={"User-Agent": "Mozilla/5.0 (compatible; madoka-forecast/0.2)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return []

    out: list[MarketPrior] = []
    for ev in data.get("events") or []:
        for m in ev.get("markets") or []:
            if m.get("closed"):
                continue
            try:
                outcomes = json.loads(m.get("outcomes") or "[]")
                prices = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
                vol = float(m.get("volumeNum") or m.get("volume") or 0.0)
            except Exception:
                continue
            if not outcomes or len(outcomes) != len(prices):
                continue
            out.append(
                MarketPrior(
                    question=str(m.get("question") or ev.get("title") or ""),
                    outcomes=tuple(str(o) for o in outcomes),
                    prices=tuple(round(p, 4) for p in prices),
                    volume_usd=round(vol, 2),
                    end_date=str(m.get("endDate") or ""),
                    slug=str(m.get("slug") or ev.get("slug") or ""),
                )
            )
            if len(out) >= limit:
                return out
    return out

"""Zero-key Polymarket Gamma API cross-market prior fetcher & shared query utilities."""

from __future__ import annotations

import json
import re
import urllib.parse
from dataclasses import dataclass

from madoka_forecast.tools._http import fetch_json

GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/public-search"

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "are",
        "was",
        "were",
        "not",
        "but",
        "can",
        "could",
        "would",
        "should",
        "out",
        "its",
        "you",
        "all",
        "any",
        "how",
        "who",
        "why",
        "may",
        "per",
        "day",
        "days",
        "get",
        "set",
        "via",
        "one",
        "two",
        "what",
        "will",
        "which",
        "when",
        "where",
        "whom",
        "whose",
        "does",
        "have",
        "has",
        "had",
        "been",
        "being",
        "with",
        "from",
        "that",
        "this",
        "these",
        "those",
        "there",
        "their",
        "than",
        "then",
        "into",
        "onto",
        "over",
        "under",
        "above",
        "below",
        "between",
        "during",
        "before",
        "after",
        "until",
        "through",
        "about",
        "against",
        "among",
        "least",
        "most",
        "more",
        "less",
        "much",
        "many",
        "total",
        "average",
        "number",
        "percent",
        "percentage",
        "price",
        "value",
        "rate",
        "level",
        "index",
        "score",
        "figure",
        "report",
        "reported",
        "according",
        "question",
        "resolve",
        "resolves",
        "close",
        "closes",
        "date",
        "time",
        "year",
        "month",
        "week",
        "daily",
        "weekly",
        "monthly",
        "annual",
        "first",
        "second",
        "third",
        "next",
        "last",
        "end",
        "start",
        "january",
        "february",
        "march",
        "april",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
        "2025",
        "2026",
        "2027",
        "2028",
        "2029",
        "2030",
    }
)


def extract_search_query(title: str, *, max_terms: int = 6) -> str:
    """Extract high-signal entity/topic terms from a forecast title for market search."""
    cleaned = re.sub(r"[^a-zA-Z0-9\-\s]", " ", title)
    raw_tokens = [tok.strip("-") for tok in cleaned.split()]
    seen: set[str] = set()
    proper: list[str] = []
    regular: list[str] = []
    for idx, tok in enumerate(raw_tokens):
        low = tok.lower()
        if not tok or low in _STOPWORDS or low in seen:
            continue
        if low.isdigit():
            continue
        # Keep short uppercase acronyms (AI, US, UK, EU, GDP, CPI, BTC, ETH, FED, NBA, NFL, WTI, F1)
        is_acronym = len(tok) >= 2 and tok.isupper() and tok.isalpha()
        if not is_acronym and len(low) < 3:
            continue
        seen.add(low)
        # Prioritize mid-sentence capitalized proper nouns & acronyms
        if is_acronym or (idx > 0 and tok[0].isupper()):
            proper.append(tok)
        else:
            regular.append(tok)
    selected = (proper + regular)[:max_terms]
    return " ".join(selected)


_CANONICAL_ALIASES = {
    "federal": "fed",
    "fomc": "fed",
    "bitcoin": "btc",
    "ethereum": "eth",
    "solana": "sol",
    "inflation": "cpi",
    "crude": "oil",
    "wti": "oil",
    "brent": "oil",
    "nvidia": "nvda",
    "tesla": "tsla",
    "apple": "aapl",
    "microsoft": "msft",
    "amazon": "amzn",
    "google": "googl",
    "alphabet": "googl",
}


def _norm_tok(tok: str) -> str:
    low = tok.lower()
    return _CANONICAL_ALIASES.get(low, low)


def relevance_score(query: str, candidate_text: str) -> float:
    """Token recall score of query terms appearing in candidate market text."""
    q_terms = {
        _norm_tok(t)
        for t in re.findall(r"[a-zA-Z0-9]+", query)
        if len(t) >= 2 and t.lower() not in _STOPWORDS and not t.isdigit()
    }
    if not q_terms:
        return 0.0
    c_terms = {_norm_tok(t) for t in re.findall(r"[a-zA-Z0-9]+", candidate_text)}
    hits = sum(1 for t in q_terms if t in c_terms)
    return hits / len(q_terms)


@dataclass(frozen=True)
class MarketPrior:
    question: str
    outcomes: tuple[str, ...]
    prices: tuple[float, ...]
    volume_usd: float
    end_date: str
    slug: str
    relevance: float = 0.0


def search_polymarket_priors(
    query: str,
    *,
    limit: int = 5,
    min_relevance: float = 0.0,
    timeout: int = 12,
) -> list[MarketPrior]:
    """Search active Polymarket markets for cross-market probability priors."""
    q_str = query.strip()
    if not q_str:
        return []
    qs = urllib.parse.urlencode({"q": q_str, "limit_per_type": max(limit * 2, 6)})
    try:
        data = fetch_json(f"{GAMMA_EVENTS_URL}?{qs}", timeout=timeout, retries=3)
    except Exception:
        return []

    out: list[MarketPrior] = []
    for ev in data.get("events") or []:
        ev_title = str(ev.get("title") or "")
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
            q_text = str(m.get("question") or ev_title)
            rel = relevance_score(q_str, f"{ev_title} {q_text}")
            if rel < min_relevance:
                continue
            out.append(
                MarketPrior(
                    question=q_text,
                    outcomes=tuple(str(o) for o in outcomes),
                    prices=tuple(round(p, 4) for p in prices),
                    volume_usd=round(vol, 2),
                    end_date=str(m.get("endDate") or ""),
                    slug=str(m.get("slug") or ev.get("slug") or ""),
                    relevance=round(rel, 3),
                )
            )
    out.sort(key=lambda p: (p.relevance, p.volume_usd), reverse=True)
    return out[:limit]

"""Deribit Options-Implied Risk-Neutral Distribution Extractor (zero API key).

Uses live option mark prices across strikes for a target expiry (e.g. `1JAN27`,
`15JAN27`) and extracts risk-neutral CDF points via Breeden-Litzenberger
finite differences on call spreads: P(S_T <= K) ≈ 1 + dC(K)/dK.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass

from madoka_forecast.cdf import QuestionScaling, cdf_from_quantiles

DERIBIT_BOOK_URL = (
    "https://www.deribit.com/api/v2/public/get_book_summary_by_currency"
    "?currency={currency}&kind=option"
)


@dataclass(frozen=True)
class ImpliedDistribution:
    currency: str
    expiry: str
    underlying_price: float
    cdf_points: tuple[tuple[float, float], ...]  # sorted (strike, P(S_T <= strike))

    def prob_below(self, level: float) -> float:
        pts = self.cdf_points
        if level <= pts[0][0]:
            return pts[0][1]
        if level >= pts[-1][0]:
            return pts[-1][1]
        for i in range(len(pts) - 1):
            k0, p0 = pts[i]
            k1, p1 = pts[i + 1]
            if k0 <= level <= k1:
                t = (level - k0) / max(k1 - k0, 1e-9)
                return p0 + t * (p1 - p0)
        return pts[-1][1]

    def to_metaculus_cdf(
        self, scaling: QuestionScaling, *, uniform_mix: float = 0.02
    ) -> list[float]:
        # Convert monotonically increasing (strike, cdf_prob) points into {p: strike} anchors
        q_map: dict[float, float] = {}
        last_p = 0.0
        for strike, prob in self.cdf_points:
            p = min(0.995, max(0.005, prob))
            if p > last_p + 1e-4:
                q_map[p] = strike
                last_p = p
        if len(q_map) < 2:
            raise ValueError("Insufficient distinct strike probabilities for CDF construction")
        return cdf_from_quantiles(q_map, scaling, uniform_mix=uniform_mix)


def _pav_non_decreasing(ys: list[float]) -> list[float]:
    """Pool Adjacent Violators algorithm for isotonic regression (enforces monotonicity)."""
    blocks: list[list[float]] = []  # [sum, count]
    for y in ys:
        blocks.append([y, 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b = blocks.pop()
            blocks[-1][0] += b[0]
            blocks[-1][1] += b[1]
    out: list[float] = []
    for s, c in blocks:
        out.extend([s / c] * int(c))
    return out


def fetch_implied_distribution(
    currency: str,
    expiry: str,
    *,
    timeout: int = 20,
) -> ImpliedDistribution:
    """Fetch live Deribit option chain for `currency` (BTC/ETH) and `expiry` (e.g. `15JAN27`)."""
    url = DERIBIT_BOOK_URL.format(currency=currency.upper())
    req = urllib.request.Request(url, headers={"User-Agent": "madoka-forecast/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode())

    rows = payload.get("result") or []
    calls: dict[float, float] = {}
    underlying = None

    prefix = f"{currency.upper()}-{expiry.upper()}-"
    for r in rows:
        name = r.get("instrument_name", "")
        if not name.startswith(prefix) or not name.endswith("-C"):
            continue
        parts = name.split("-")
        if len(parts) != 4:
            continue
        strike = float(parts[2])
        mark_coin = r.get("mark_price")
        u_price = r.get("underlying_price")
        if mark_coin is None or u_price is None:
            continue
        underlying = float(u_price)
        # Deribit inverse options quote mark_price in coin; multiply by underlying for USD call value
        calls[strike] = float(mark_coin) * underlying

    if underlying is None or len(calls) < 4:
        raise ValueError(f"Insufficient call strikes for {currency}-{expiry} (found {len(calls)})")

    strikes = sorted(calls.keys())
    prices = [calls[k] for k in strikes]

    # Breeden-Litzenberger digital CDF on midpoints between consecutive strikes:
    # P(S_T <= K_mid) = 1 + (C(K_{i+1}) - C(K_i)) / (K_{i+1} - K_i)
    mid_strikes: list[float] = []
    raw_cdf: list[float] = []
    for i in range(len(strikes) - 1):
        dk = strikes[i + 1] - strikes[i]
        dc = prices[i + 1] - prices[i]
        p = 1.0 + dc / dk
        mid_strikes.append(0.5 * (strikes[i] + strikes[i + 1]))
        raw_cdf.append(min(0.999, max(0.001, p)))

    iso_cdf = _pav_non_decreasing(raw_cdf)
    pts = tuple((mid_strikes[i], round(iso_cdf[i], 6)) for i in range(len(mid_strikes)))
    return ImpliedDistribution(
        currency=currency.upper(),
        expiry=expiry.upper(),
        underlying_price=underlying,
        cdf_points=pts,
    )

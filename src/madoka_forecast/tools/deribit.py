"""Deribit Options-Implied Risk-Neutral Distribution Extractor (zero API key).

Uses live option mark prices across strikes for a target expiry (e.g. `1JAN27`,
`15JAN27`) and extracts risk-neutral CDF points via Breeden-Litzenberger
finite differences on call spreads: P(S_T <= K) ≈ 1 + dC(K)/dK.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from madoka_forecast.cdf import QuestionScaling, cdf_from_quantiles
from madoka_forecast.tools._http import fetch_json

DERIBIT_BOOK_URL = (
    "https://www.deribit.com/api/v2/public/get_book_summary_by_currency"
    "?currency={currency}&kind=option"
)

_MONTH_MAP = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}


def parse_deribit_expiry(code: str) -> datetime | None:
    """Parse Deribit expiry code (e.g. '29JAN27' or '2JAN27') into 08:00 UTC datetime."""
    s = code.strip().upper()
    if len(s) not in (6, 7):
        return None
    day_s = s[:-5]
    mon_s = s[-5:-2]
    yr_s = s[-2:]
    if not (day_s.isdigit() and yr_s.isdigit() and mon_s in _MONTH_MAP):
        return None
    try:
        return datetime(2000 + int(yr_s), _MONTH_MAP[mon_s], int(day_s), 8, 0, tzinfo=timezone.utc)
    except ValueError:
        return None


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

    def quantile(self, prob: float) -> float:
        """Invert the isotonic CDF via piecewise linear interpolation."""
        pts = self.cdf_points
        if prob <= pts[0][1]:
            return pts[0][0]
        if prob >= pts[-1][1]:
            return pts[-1][0]
        for i in range(len(pts) - 1):
            k0, p0 = pts[i]
            k1, p1 = pts[i + 1]
            if p0 <= prob <= p1:
                if p1 - p0 < 1e-12:
                    return 0.5 * (k0 + k1)
                t = (prob - p0) / (p1 - p0)
                return k0 + t * (k1 - k0)
        return pts[-1][0]

    def summary_quantiles(self) -> dict[str, float]:
        return {
            f"{p:.2f}": round(self.quantile(p), 2)
            for p in (0.05, 0.20, 0.50, 0.80, 0.95)
        }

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


def _distribution_from_rows(
    rows: list[dict],
    currency: str,
    expiry: str,
) -> ImpliedDistribution:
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


def fetch_implied_distribution(
    currency: str,
    expiry: str,
    *,
    timeout: int = 20,
) -> ImpliedDistribution:
    """Fetch live Deribit option chain for `currency` (BTC/ETH) and `expiry` (e.g. `15JAN27`)."""
    url = DERIBIT_BOOK_URL.format(currency=currency.upper())
    payload = fetch_json(url, timeout=timeout)
    rows = payload.get("result") or []
    return _distribution_from_rows(rows, currency, expiry)


def fetch_nearest_implied_distribution(
    currency: str,
    target_dt: datetime,
    *,
    min_strikes: int = 6,
    timeout: int = 20,
) -> ImpliedDistribution:
    """Fetch live Deribit option chain and pick the liquid expiry nearest to `target_dt`."""
    cur = currency.upper()
    url = DERIBIT_BOOK_URL.format(currency=cur)
    payload = fetch_json(url, timeout=timeout)
    rows = payload.get("result") or []

    strike_counts: dict[str, int] = {}
    for r in rows:
        name = str(r.get("instrument_name") or "")
        if not name.startswith(f"{cur}-") or not name.endswith("-C"):
            continue
        parts = name.split("-")
        if len(parts) != 4:
            continue
        if r.get("mark_price") is None or r.get("underlying_price") is None:
            continue
        exp = parts[1]
        strike_counts[exp] = strike_counts.get(exp, 0) + 1

    target_utc = target_dt.astimezone(timezone.utc) if target_dt.tzinfo else target_dt.replace(tzinfo=timezone.utc)
    candidates: list[tuple[float, str]] = []
    for exp, cnt in strike_counts.items():
        if cnt < min_strikes:
            continue
        exp_dt = parse_deribit_expiry(exp)
        if exp_dt is None:
            continue
        diff_s = abs((exp_dt - target_utc).total_seconds())
        candidates.append((diff_s, exp))

    if not candidates:
        raise ValueError(f"No Deribit {cur} expiry with >= {min_strikes} call strikes found")
    candidates.sort(key=lambda x: x[0])
    return _distribution_from_rows(rows, cur, candidates[0][1])

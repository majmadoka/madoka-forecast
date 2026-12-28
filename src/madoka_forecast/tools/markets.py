"""Zero-key Financial Markets (Yahoo Finance v8) & Macro (FRED CSV) quantitative priors.

Covers ~15% of Metaculus MiniBench & FutureEval questions (equities, indices,
commodities, Treasury yields, FX, macro series):
- Fetches daily OHLCV via Yahoo Finance v8 chart API (no API key).
- Computes 20d/60d annualized realized volatility & fat-tailed log-normal horizon
  quantiles / threshold probabilities for calibrated base-rate forecasting.
- Fetches official FRED CSV series (DFF, CPIAUCSL, UNRATE, DGS10, etc.) zero-key.
"""

from __future__ import annotations

import csv
import io
import math
import re
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timezone

from madoka_forecast.tools._http import fetch_json, fetch_text

YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range={range_}&interval={interval}"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"

_YAHOO_QUOTE_URL_RE = re.compile(r"finance\.yahoo\.com/quote/([A-Za-z0-9%^.=_-]+)", re.I)
_FRED_URL_RE = re.compile(
    r"fred\.stlouisfed\.org/(?:series/|graph/fredgraph\.csv\?[^\s\"']*?\bid=)([A-Za-z0-9_]+)",
    re.I,
)
_US_MACRO_CONTEXT_RE = re.compile(
    r"\b(?:u\.?s\.?a?\.?|united\s+states|american|bls|bureau\s+of\s+labor|"
    r"department\s+of\s+labor|federal\s+reserve|fomc|bea|census\s+bureau)\b",
    re.I,
)

# Series unambiguously specific to the US (safe without explicit US qualifier)
_US_INTRINSIC_FRED_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\binitial\s+(?:unemployment|jobless)\s+claims\b|\bicsa\b", "ICSA"),
    (r"\bcontinuing\s+(?:unemployment|jobless)\s+claims\b|\bccsa\b", "CCSA"),
    (r"\bnonfarm\s+payrolls?\b|\bpayems\b", "PAYEMS"),
    (r"\bfederal\s+funds\s+(?:effective\s+)?rate\b|\bfed\s+funds\b|\bfomc\b|\bdff\b", "DFF"),
    (r"\b30[\s-]*year\s+(?:fixed\s+)?mortgage\b|\bmortgage30us\b", "MORTGAGE30US"),
    (r"\bmichigan\s+consumer\s+sentiment\b|\bumcsent\b", "UMCSENT"),
    (r"\b10[\s-]*year\s+(?:u\.?s\.?\s+)?treasury\s+(?:constant\s+maturity|yield)\b|\bdgs10\b", "DGS10"),
)

# Generic macro names that require US context so foreign questions (e.g. Estonia/Japan) are never polluted
_US_SCOPED_FRED_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bunemployment\s+rate\b|\bunrate\b", "UNRATE"),
    (r"\bconsumer\s+price\s+index\b|\bcpi\b|\bcpiaucsl\b", "CPIAUCSL"),
    (r"\bpce\s+(?:price\s+index|inflation)\b|\bpcepi\b", "PCEPI"),
    (r"\bretail\s+(?:and\s+food\s+services\s+)?sales\b|\brsafs\b", "RSAFS"),
    (r"\bgross\s+domestic\s+product\b|\breal\s+gdp\b|\bgdp\b", "GDP"),
)


def extract_fred_series(text: str, *, max_series: int = 2) -> list[str]:
    """Deterministically extract official FRED series IDs with foreign-country guard."""
    found: list[str] = []

    def _add(sid: str) -> None:
        clean = sid.strip().upper()
        if clean and clean not in found:
            found.append(clean)

    for m in _FRED_URL_RE.finditer(text):
        _add(m.group(1))
        if len(found) >= max_series:
            return found

    lowered = text.lower()
    for pat, sid in _US_INTRINSIC_FRED_PATTERNS:
        if re.search(pat, lowered):
            _add(sid)
            if len(found) >= max_series:
                return found

    if _US_MACRO_CONTEXT_RE.search(text):
        for pat, sid in _US_SCOPED_FRED_PATTERNS:
            if re.search(pat, lowered):
                _add(sid)
                if len(found) >= max_series:
                    break
    return found

_MARKET_ALIAS_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bs&p\s*500\b|\bsp500\b|\b\^gspc\b", "^GSPC"),
    (r"\bnasdaq[\s-]*100\b|\b\^ndx\b", "^NDX"),
    (r"\bnasdaq\b|\b\^ixic\b", "^IXIC"),
    (r"\bdow\s+jones\b|\bdjia\b|\b\^dji\b", "^DJI"),
    (r"\b10[\s-]*year\s+(?:u\.?s\.?\s+)?treasury\b|\b\^tnx\b", "^TNX"),
    (r"\bvix\b|\b\^vix\b", "^VIX"),
    (r"\bbrent\b", "BZ=F"),
    (r"\bwti\b|\bcrude\s+oil\b", "CL=F"),
    (r"\bgold\b|\bxau\b", "GC=F"),
    (r"\bsilver\b|\bxag\b", "SI=F"),
    (r"\beur/?usd\b", "EURUSD=X"),
    (r"\busd/?jpy\b", "JPY=X"),
    (r"\bnvidia\b|\bnvda\b", "NVDA"),
    (r"\btesla\b|\btsla\b", "TSLA"),
    (r"\bapple\b|\baapl\b", "AAPL"),
    (r"\bmicrosoft\b|\bmsft\b", "MSFT"),
    (r"\bamazon\b|\bamzn\b", "AMZN"),
    (r"\balphabet\b|\bgoogl?\b", "GOOGL"),
    (r"\bmeta\s+platforms\b|\bmeta\s+stock\b", "META"),
    (r"\btsmc\b|\btaiwan\s+semiconductor\b", "TSM"),
)


def extract_market_tickers(text: str, *, max_tickers: int = 2) -> list[str]:
    """Deterministically extract Yahoo Finance tickers from question text/URLs."""
    found: list[str] = []

    def _add(sym: str) -> None:
        clean = urllib.parse.unquote(sym).strip().rstrip("/.,;:").upper()
        if clean and clean not in found:
            found.append(clean)

    for m in _YAHOO_QUOTE_URL_RE.finditer(text):
        _add(m.group(1))
        if len(found) >= max_tickers:
            return found

    lowered = text.lower()
    for pat, ticker in _MARKET_ALIAS_PATTERNS:
        if re.search(pat, lowered):
            # Avoid adding ^IXIC if ^NDX already matched from "Nasdaq-100"
            if ticker == "^IXIC" and "^NDX" in found:
                continue
            _add(ticker)
            if len(found) >= max_tickers:
                break
    return found

# Standard normal z-scores for key quantiles
_Z_SCORES = {
    0.05: -1.6448536269514722,
    0.20: -0.8416212335729143,
    0.50: 0.0,
    0.80: 0.8416212335729143,
    0.95: 1.6448536269514722,
}


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _annualized_vol(closes: list[float], window: int, periods_per_year: float) -> float | None:
    if len(closes) < window + 1:
        return None
    slice_c = closes[-(window + 1) :]
    rets = [math.log(slice_c[i] / slice_c[i - 1]) for i in range(1, len(slice_c)) if slice_c[i - 1] > 0 and slice_c[i] > 0]
    if len(rets) < 2:
        return None
    mean_r = sum(rets) / len(rets)
    var = sum((r - mean_r) ** 2 for r in rets) / (len(rets) - 1)
    return math.sqrt(var * periods_per_year)


def _pct_return(closes: list[float], lookback: int) -> float | None:
    if len(closes) <= lookback or closes[-(lookback + 1)] == 0:
        return None
    return (closes[-1] / closes[-(lookback + 1)]) - 1.0


@dataclass(frozen=True)
class MarketSummary:
    symbol: str
    name: str
    currency: str
    latest_date: str
    latest_price: float
    high_52w: float | None
    low_52w: float | None
    ret_5d: float | None
    ret_20d: float | None
    ret_60d: float | None
    vol_20d_ann: float | None
    vol_60d_ann: float | None
    observations: int

    @property
    def blended_vol_ann(self) -> float:
        """Blend 20d & 60d realized vol (fallback 0.30 if series is too short)."""
        if self.vol_20d_ann is not None and self.vol_60d_ann is not None:
            return 0.6 * self.vol_20d_ann + 0.4 * self.vol_60d_ann
        return self.vol_20d_ann or self.vol_60d_ann or 0.30

    def _sigma_t(self, horizon_days: float, *, tail_scale: float = 1.15) -> float:
        t_years = max(horizon_days, 0.25) / 365.0
        return max(self.blended_vol_ann * math.sqrt(t_years) * tail_scale, 1e-4)

    def horizon_quantiles(
        self,
        horizon_days: float,
        *,
        tail_scale: float = 1.15,
        annual_drift: float = 0.0,
    ) -> dict[str, float]:
        """Drift-neutral (or user-drift) fat-tailed log-normal price quantiles."""
        if self.latest_price <= 0:
            raise ValueError("Log-normal horizon projection requires positive latest_price")
        t_years = max(horizon_days, 0.25) / 365.0
        sigma_t = self._sigma_t(horizon_days, tail_scale=tail_scale)
        mu = (annual_drift - 0.5 * (self.blended_vol_ann**2)) * t_years
        return {
            f"{q:.2f}": round(self.latest_price * math.exp(mu + sigma_t * z), 4)
            for q, z in _Z_SCORES.items()
        }

    def prob_above(
        self,
        target: float,
        horizon_days: float,
        *,
        tail_scale: float = 1.15,
        annual_drift: float = 0.0,
    ) -> float:
        """Calibrated P(S_T >= target) clipped to [0.005, 0.995]."""
        if target <= 0 or self.latest_price <= 0:
            raise ValueError("Target and latest_price must be positive for log-normal model")
        t_years = max(horizon_days, 0.25) / 365.0
        sigma_t = self._sigma_t(horizon_days, tail_scale=tail_scale)
        mu = (annual_drift - 0.5 * (self.blended_vol_ann**2)) * t_years
        z = (math.log(target / self.latest_price) - mu) / sigma_t
        p = 1.0 - _norm_cdf(z)
        return round(min(0.995, max(0.005, p)), 4)

    def prob_below(
        self,
        target: float,
        horizon_days: float,
        *,
        tail_scale: float = 1.15,
        annual_drift: float = 0.0,
    ) -> float:
        return round(
            min(0.995, max(0.005, 1.0 - self.prob_above(target, horizon_days, tail_scale=tail_scale, annual_drift=annual_drift))),
            4,
        )


def parse_yahoo_chart_payload(payload: dict) -> MarketSummary:
    """Parse Yahoo Finance v8 chart JSON into a MarketSummary."""
    results = (payload.get("chart") or {}).get("result") or []
    if not results:
        err = (payload.get("chart") or {}).get("error")
        raise ValueError(f"Empty Yahoo Finance chart payload: {err}")

    node = results[0]
    meta = node.get("meta") or {}
    symbol = str(meta.get("symbol") or "UNKNOWN")
    name = str(meta.get("shortName") or meta.get("longName") or symbol)
    currency = str(meta.get("currency") or "USD")

    timestamps = node.get("timestamp") or []
    quotes = ((node.get("indicators") or {}).get("quote") or [{}])[0]
    raw_closes = quotes.get("close") or []

    pairs: list[tuple[int, float]] = []
    for ts, c in zip(timestamps, raw_closes):
        if ts is not None and c is not None:
            pairs.append((int(ts), float(c)))

    if not pairs:
        raise ValueError(f"No valid close prices returned for {symbol}")

    closes = [p[1] for p in pairs]
    latest_ts, latest_close = pairs[-1]
    latest_price = float(meta.get("regularMarketPrice") or latest_close)
    latest_date = datetime.fromtimestamp(latest_ts, tz=timezone.utc).strftime("%Y-%m-%d")

    periods_per_year = 365.0 if symbol.upper().endswith("-USD") else 252.0
    vol_20 = _annualized_vol(closes, 20, periods_per_year)
    vol_60 = _annualized_vol(closes, 60, periods_per_year)

    return MarketSummary(
        symbol=symbol,
        name=name,
        currency=currency,
        latest_date=latest_date,
        latest_price=round(latest_price, 4),
        high_52w=round(float(meta["fiftyTwoWeekHigh"]), 4) if meta.get("fiftyTwoWeekHigh") is not None else None,
        low_52w=round(float(meta["fiftyTwoWeekLow"]), 4) if meta.get("fiftyTwoWeekLow") is not None else None,
        ret_5d=round(r5, 4) if (r5 := _pct_return(closes, 5)) is not None else None,
        ret_20d=round(r20, 4) if (r20 := _pct_return(closes, 20)) is not None else None,
        ret_60d=round(r60, 4) if (r60 := _pct_return(closes, 60)) is not None else None,
        vol_20d_ann=round(vol_20, 4) if vol_20 is not None else None,
        vol_60d_ann=round(vol_60, 4) if vol_60 is not None else None,
        observations=len(closes),
    )


def fetch_market_summary(
    symbol: str,
    *,
    range_: str = "6mo",
    interval: str = "1d",
    timeout: int = 18,
) -> MarketSummary:
    """Fetch live spot + volatility summary from Yahoo Finance v8 (zero API key)."""
    encoded = urllib.parse.quote(symbol.strip(), safe="")
    url = YAHOO_CHART_URL.format(symbol=encoded, range_=range_, interval=interval)
    payload = fetch_json(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"},
        timeout=timeout,
    )
    return parse_yahoo_chart_payload(payload)


@dataclass(frozen=True)
class FredSummary:
    series_id: str
    latest_date: str
    latest_value: float
    prev_date: str | None
    prev_value: float | None
    delta: float | None
    pct_change: float | None
    recent: tuple[tuple[str, float], ...]
    observations: int
    mean_4: float | None = None
    recent_deltas: tuple[tuple[str, float], ...] = ()
    delta_mean_6: float | None = None
    delta_sd_6: float | None = None


def parse_fred_csv(series_id: str, csv_text: str) -> FredSummary:
    """Parse FRED CSV (`observation_date,VALUE`) skipping missing `.` entries."""
    reader = csv.reader(io.StringIO(csv_text))
    rows: list[tuple[str, float]] = []
    for idx, row in enumerate(reader):
        if idx == 0 or len(row) < 2:
            continue
        date_s, val_s = row[0].strip(), row[1].strip()
        if not val_s or val_s == ".":
            continue
        try:
            rows.append((date_s, float(val_s)))
        except ValueError:
            continue
    if not rows:
        raise ValueError(f"No valid numeric observations parsed for FRED series {series_id}")

    latest_date, latest_val = rows[-1]
    prev_date, prev_val = rows[-2] if len(rows) >= 2 else (None, None)
    delta = round(latest_val - prev_val, 6) if prev_val is not None else None
    pct = round((latest_val - prev_val) / abs(prev_val), 6) if (prev_val is not None and prev_val != 0) else None

    tail4 = [v for _, v in rows[-4:]]
    mean_4 = round(sum(tail4) / len(tail4), 4) if tail4 else None

    deltas_all = [
        (rows[i][0], round(rows[i][1] - rows[i - 1][1], 4))
        for i in range(max(1, len(rows) - 6), len(rows))
    ]
    d_vals = [d for _, d in deltas_all]
    delta_mean_6 = round(sum(d_vals) / len(d_vals), 4) if d_vals else None
    delta_sd_6: float | None = None
    if len(d_vals) >= 2 and delta_mean_6 is not None:
        var = sum((x - delta_mean_6) ** 2 for x in d_vals) / (len(d_vals) - 1)
        delta_sd_6 = round(math.sqrt(var), 4)

    return FredSummary(
        series_id=series_id.upper(),
        latest_date=latest_date,
        latest_value=latest_val,
        prev_date=prev_date,
        prev_value=prev_val,
        delta=delta,
        pct_change=pct,
        recent=tuple(rows[-6:]),
        observations=len(rows),
        mean_4=mean_4,
        recent_deltas=tuple(deltas_all),
        delta_mean_6=delta_mean_6,
        delta_sd_6=delta_sd_6,
    )


def fetch_fred_series(series_id: str, *, timeout: int = 20) -> FredSummary:
    """Fetch official FRED macro series via public CSV endpoint (zero API key)."""
    sid = series_id.strip().upper()
    url = FRED_CSV_URL.format(series_id=urllib.parse.quote(sid, safe=""))
    text, _ = fetch_text(url, timeout=timeout)
    return parse_fred_csv(sid, text)

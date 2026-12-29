"""Zero-key DeFiLlama TVL & volatility prior fetcher.

Uses public DeFiLlama REST endpoints (`api.llama.fi`):
- Historical chain TVL: `/v2/historicalChainTvl/{chain}`
- Historical protocol TVL: `/protocol/{slug}`
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import quote

from madoka_forecast.tools._http import fetch_json

DEFILLAMA_BASE = "https://api.llama.fi"


@dataclass(frozen=True)
class DefiLlamaTvlSummary:
    kind: str  # "chain" | "protocol"
    name: str
    latest_date: str
    latest_tvl_usd: float
    change_7d_pct: float | None
    change_30d_pct: float | None
    vol_30d_ann: float | None
    observations: int

    @property
    def effective_vol_ann(self) -> float:
        if self.vol_30d_ann is not None and self.vol_30d_ann > 0.05:
            return min(3.0, self.vol_30d_ann)
        return 0.80  # conservative default DeFi TVL annual vol

    def horizon_quantiles(self, horizon_days: float, fat_tail_scale: float = 1.25) -> dict[str, float]:
        """Fat-tailed zero-drift log-normal TVL quantiles over `horizon_days` calendar days."""
        t = max(1.0, float(horizon_days)) / 365.0
        sigma_t = self.effective_vol_ann * math.sqrt(t) * fat_tail_scale
        z_map = {
            "0.05": -1.64485,
            "0.20": -0.84162,
            "0.50": 0.0,
            "0.80": 0.84162,
            "0.95": 1.64485,
        }
        return {
            q: round(self.latest_tvl_usd * math.exp(-0.5 * sigma_t * sigma_t + z * sigma_t), 2)
            for q, z in z_map.items()
        }


def _summarize_points(kind: str, name: str, points: list[tuple[str, float]]) -> DefiLlamaTvlSummary:
    clean = [(d, float(v)) for d, v in points if v is not None and float(v) > 0]
    if not clean:
        raise ValueError(f"No positive TVL points returned by DeFiLlama for {kind}={name}")

    latest_date, latest_val = clean[-1]
    change_7d = ((latest_val / clean[-8][1]) - 1.0) * 100.0 if len(clean) >= 8 else None
    change_30d = ((latest_val / clean[-31][1]) - 1.0) * 100.0 if len(clean) >= 31 else None

    tail = clean[-31:]
    log_rets = [math.log(tail[i][1] / tail[i - 1][1]) for i in range(1, len(tail)) if tail[i - 1][1] > 0]
    vol_30d = None
    if len(log_rets) >= 5:
        mean_r = sum(log_rets) / len(log_rets)
        var = sum((r - mean_r) ** 2 for r in log_rets) / (len(log_rets) - 1)
        vol_30d = round(math.sqrt(var * 365.0), 4)

    return DefiLlamaTvlSummary(
        kind=kind,
        name=name,
        latest_date=latest_date,
        latest_tvl_usd=round(latest_val, 2),
        change_7d_pct=round(change_7d, 2) if change_7d is not None else None,
        change_30d_pct=round(change_30d, 2) if change_30d is not None else None,
        vol_30d_ann=vol_30d,
        observations=len(clean),
    )


def _ts_to_iso(ts: int | float) -> str:
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime("%Y-%m-%d")


def fetch_defillama_chain_tvl(chain: str, *, timeout: int = 12) -> DefiLlamaTvlSummary:
    """Fetch historical daily TVL for a DeFiLlama chain (e.g. 'Ethereum', 'Solana', 'Stable')."""
    url = f"{DEFILLAMA_BASE}/v2/historicalChainTvl/{quote(chain.strip())}"
    raw = fetch_json(url, timeout=timeout)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Unexpected DeFiLlama chain response for {chain!r}")
    points = [(_ts_to_iso(item["date"]), float(item["tvl"])) for item in raw if "date" in item and "tvl" in item]
    return _summarize_points("chain", chain.strip(), points)


def fetch_defillama_protocol_tvl(slug: str, *, timeout: int = 12) -> DefiLlamaTvlSummary:
    """Fetch historical daily TVL for a DeFiLlama protocol slug (e.g. 'aave', 'lido', 'morpho-blue')."""
    url = f"{DEFILLAMA_BASE}/protocol/{quote(slug.strip().lower())}"
    raw = fetch_json(url, timeout=timeout)
    if not isinstance(raw, dict):
        raise ValueError(f"Unexpected DeFiLlama protocol response for {slug!r}")
    tvl_series = raw.get("tvl") or []
    points = [
        (_ts_to_iso(item["date"]), float(item["totalLiquidityUSD"]))
        for item in tvl_series
        if isinstance(item, dict) and "date" in item and "totalLiquidityUSD" in item
    ]
    display_name = str(raw.get("name") or slug.strip())
    return _summarize_points("protocol", display_name, points)


def extract_defillama_targets(text: str, *, max_targets: int = 2) -> list[tuple[str, str]]:
    """Deterministically extract `(kind, slug_or_chain)` pairs from URLs or explicit TVL phrasing."""
    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(kind: str, name: str) -> None:
        clean = name.strip().strip("/.,;:()[]\"'")
        if not clean:
            return
        key = (kind, clean.lower())
        if key not in seen and len(found) < max_targets:
            seen.add(key)
            found.append((kind, clean))

    for kind, slug in re.findall(
        r"defillama\.com/(chain|protocol)/([A-Za-z0-9_%\-\.]+)",
        text,
        flags=re.IGNORECASE,
    ):
        _add(kind.lower(), slug)

    # Fallback: "<Name>'s total DeFi TVL" when DefiLlama is mentioned without a direct chain URL
    if not found and "defillama" in text.lower():
        for m in re.finditer(
            r"\b([A-Z][A-Za-z0-9\-]{1,24})(?:'s|’s)\s+(?:total\s+)?(?:defi\s+)?tvl\b",
            text,
            flags=re.IGNORECASE,
        ):
            _add("chain", m.group(1))

    return found

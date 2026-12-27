"""Open-Meteo Multi-Model Ensemble Weather Forecaster (zero API key).

Directly covers ~25% of Metaculus MiniBench questions (airport snowfall,
temperature thresholds, 850 hPa pressure-level temps, precipitation).
Combines ECMWF IFS 0.25 (50 members) + GFS Seamless (30 members) and applies
Jeffreys prior smoothing to prevent suicidal 0%/100% log-score blowups.
"""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from dataclasses import dataclass

ENSEMBLE_ENDPOINT = "https://ensemble-api.open-meteo.com/v1/ensemble"
DEFAULT_MODELS = ("ecmwf_ifs025", "gfs_seamless")


@dataclass(frozen=True)
class EnsembleSummary:
    variable: str
    target_time: str
    models: tuple[str, ...]
    members: tuple[float, ...]

    @property
    def count(self) -> int:
        return len(self.members)

    @property
    def mean(self) -> float:
        return sum(self.members) / len(self.members)

    def quantile(self, q: float) -> float:
        xs = sorted(self.members)
        idx = q * (len(xs) - 1)
        lo = int(math.floor(idx))
        hi = min(lo + 1, len(xs) - 1)
        frac = idx - lo
        return xs[lo] * (1.0 - frac) + xs[hi] * frac

    def prob_at_least(self, threshold: float, *, prior_alpha: float = 0.5) -> float:
        """Smoothed P(X >= threshold) using Beta(alpha, alpha) Jeffreys shrinkage."""
        hits = sum(1 for x in self.members if x >= threshold)
        return (hits + prior_alpha) / (len(self.members) + 2.0 * prior_alpha)

    def prob_below(self, threshold: float, *, prior_alpha: float = 0.5) -> float:
        """Smoothed P(X < threshold) using Beta(alpha, alpha) Jeffreys shrinkage."""
        hits = sum(1 for x in self.members if x < threshold)
        return (hits + prior_alpha) / (len(self.members) + 2.0 * prior_alpha)


def fetch_daily_ensemble(
    latitude: float,
    longitude: float,
    variable: str,
    target_date: str,
    *,
    models: tuple[str, ...] = DEFAULT_MODELS,
    timezone: str = "UTC",
    timeout: int = 20,
) -> EnsembleSummary:
    """Fetch multi-model daily ensemble members (e.g. `snowfall_sum`, `temperature_2m_max`)."""
    params = urllib.parse.urlencode(
        {
            "latitude": f"{latitude:.4f}",
            "longitude": f"{longitude:.4f}",
            "daily": variable,
            "models": ",".join(models),
            "start_date": target_date,
            "end_date": target_date,
            "timezone": timezone,
        }
    )
    req = urllib.request.Request(
        f"{ENSEMBLE_ENDPOINT}?{params}",
        headers={"User-Agent": "madoka-forecast/0.1"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode())

    daily = payload.get("daily") or {}
    times = daily.get("time") or []
    if target_date not in times:
        raise ValueError(f"Target date {target_date} missing from response: {times}")
    idx = times.index(target_date)

    prefix = f"{variable}_member"
    values: list[float] = []
    for k, series in daily.items():
        if k.startswith(prefix) and isinstance(series, list) and idx < len(series):
            val = series[idx]
            if val is not None:
                values.append(float(val))
    if not values:
        raise ValueError(f"No ensemble member values returned for {variable} on {target_date}")

    return EnsembleSummary(
        variable=variable,
        target_time=target_date,
        models=models,
        members=tuple(values),
    )


def fetch_hourly_ensemble(
    latitude: float,
    longitude: float,
    variable: str,
    target_iso_hour: str,
    *,
    models: tuple[str, ...] = DEFAULT_MODELS,
    timezone: str = "UTC",
    timeout: int = 20,
) -> EnsembleSummary:
    """Fetch hourly/pressure-level ensemble (e.g. `temperature_850hPa`, target `YYYY-MM-DDTHH:00`)."""
    target_date = target_iso_hour.split("T")[0]
    params = urllib.parse.urlencode(
        {
            "latitude": f"{latitude:.4f}",
            "longitude": f"{longitude:.4f}",
            "hourly": variable,
            "models": ",".join(models),
            "start_date": target_date,
            "end_date": target_date,
            "timezone": timezone,
        }
    )
    req = urllib.request.Request(
        f"{ENSEMBLE_ENDPOINT}?{params}",
        headers={"User-Agent": "madoka-forecast/0.1"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode())

    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    if target_iso_hour not in times:
        raise ValueError(f"Target hour {target_iso_hour} missing from response")
    idx = times.index(target_iso_hour)

    prefix = f"{variable}_member"
    values: list[float] = []
    for k, series in hourly.items():
        if k.startswith(prefix) and isinstance(series, list) and idx < len(series):
            val = series[idx]
            if val is not None:
                values.append(float(val))
    if not values:
        raise ValueError(f"No hourly ensemble values returned for {variable} at {target_iso_hour}")

    return EnsembleSummary(
        variable=variable,
        target_time=target_iso_hour,
        models=models,
        members=tuple(values),
    )

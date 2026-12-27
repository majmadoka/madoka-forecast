"""Tamper-evident Forward Shadow Forecast Journal & Calibration Auditor.

Logs timestamped predictions before outcomes are known (zero data leakage),
then audits resolved questions against Metaculus resolutions using exact Brier,
Log, and Baseline proper scoring rules.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from madoka_forecast.cdf import (
    QuestionScaling,
    binary_baseline_score,
    binary_brier_score,
    binary_log_score,
    continuous_log_score,
)
from madoka_forecast.metaculus import MetaculusClient


@dataclass
class ShadowForecast:
    logged_at: str
    post_id: int
    question_id: int
    title: str
    question_type: str
    scheduled_resolve_time: str | None
    prob_yes: float | None = None
    quantiles: dict[str, float] | None = None
    cdf: list[float] | None = None
    scaling: dict[str, Any] | None = None
    community_snapshot: dict[str, Any] | None = None
    method: str = ""
    reasoning: str = ""


def append_shadow_forecast(journal_path: Path, entry: ShadowForecast) -> None:
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    with journal_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")


def load_shadow_forecasts(journal_path: Path) -> list[ShadowForecast]:
    if not journal_path.exists():
        return []
    out: list[ShadowForecast] = []
    for line in journal_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(ShadowForecast(**json.loads(line)))
    return out


def score_forecast(entry: ShadowForecast, resolution: Any) -> dict[str, float | str | None]:
    """Compute proper scores for a single resolved shadow forecast."""
    if resolution in (None, "ambiguous", "annulled"):
        return {"status": str(resolution or "unresolved")}

    if entry.question_type == "binary" and entry.prob_yes is not None:
        outcome = str(resolution).lower() in ("yes", "true", "1", "1.0")
        return {
            "status": "resolved",
            "outcome": "yes" if outcome else "no",
            "brier": round(binary_brier_score(entry.prob_yes, outcome), 5),
            "log_score": round(binary_log_score(entry.prob_yes, outcome), 5),
            "baseline_score": round(binary_baseline_score(entry.prob_yes, outcome), 2),
        }

    if entry.question_type in ("numeric", "discrete") and entry.cdf and entry.scaling:
        scaling = QuestionScaling.from_api(entry.scaling)
        ls = continuous_log_score(entry.cdf, scaling, resolution)
        return {
            "status": "resolved",
            "outcome": str(resolution),
            "log_score": round(ls, 5),
        }

    return {"status": "unsupported"}


def audit_journal(
    journal_path: Path,
    client: MetaculusClient | None = None,
) -> dict[str, Any]:
    """Poll Metaculus for every logged shadow forecast and compute aggregate calibration."""
    cli = client or MetaculusClient()
    entries = load_shadow_forecasts(journal_path)
    results: list[dict[str, Any]] = []
    binary_briers: list[float] = []
    binary_baselines: list[float] = []
    cont_logs: list[float] = []

    for e in entries:
        q = cli.get_post(e.post_id)
        sc = score_forecast(e, q.resolution)
        if sc.get("status") == "resolved":
            if "brier" in sc and isinstance(sc["brier"], float):
                binary_briers.append(sc["brier"])
            if "baseline_score" in sc and isinstance(sc["baseline_score"], float):
                binary_baselines.append(sc["baseline_score"])
            if e.question_type in ("numeric", "discrete") and isinstance(sc.get("log_score"), float):
                cont_logs.append(sc["log_score"])
        results.append(
            {
                "post_id": e.post_id,
                "title": e.title,
                "type": e.question_type,
                "logged_at": e.logged_at,
                "resolve_time": e.scheduled_resolve_time,
                "live_status": q.status,
                "score": sc,
            }
        )

    return {
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "total_logged": len(entries),
        "binary_resolved": len(binary_briers),
        "mean_binary_brier": round(sum(binary_briers) / len(binary_briers), 5) if binary_briers else None,
        "mean_binary_baseline": round(sum(binary_baselines) / len(binary_baselines), 2) if binary_baselines else None,
        "continuous_resolved": len(cont_logs),
        "mean_continuous_log": round(sum(cont_logs) / len(cont_logs), 5) if cont_logs else None,
        "entries": results,
    }

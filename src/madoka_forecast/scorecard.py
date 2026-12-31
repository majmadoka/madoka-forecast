"""Live Tournament Scorecard & Calibration Auditor.

Evaluates logged predictions in `data/live_submissions.jsonl` against live Metaculus
resolutions and official `score_data` (`peer_score`, `spot_peer_score`, `baseline_score`,
`spot_baseline_score`) while cross-checking with local exact proper scoring rules.

Uses gentle sequential pacing (`delay_s`) to avoid Metaculus HTTP 429 rate limits.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from madoka_forecast.cdf import (
    binary_baseline_score,
    binary_brier_score,
    binary_log_score,
    cdf_from_quantiles,
    continuous_baseline_score,
    continuous_log_score,
    multiclass_baseline_score,
    multiclass_log_score,
)
from madoka_forecast.metaculus import MetaculusClient, MetaculusQuestion


def load_live_submissions(log_path: Path) -> list[dict[str, Any]]:
    """Load `live_submissions.jsonl` keeping the latest record per unique `post_id`."""
    if not log_path.exists():
        return []
    by_post: dict[int, dict[str, Any]] = {}
    order: list[int] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        pid = int(rec["post_id"])
        if pid not in by_post:
            order.append(pid)
        by_post[pid] = rec
    return [by_post[pid] for pid in order]


def compute_local_score(record: dict[str, Any], q: MetaculusQuestion) -> dict[str, Any]:
    """Cross-check proper scores locally from the logged submission and live resolution."""
    res = q.resolution
    if res in (None, "ambiguous", "annulled"):
        return {"status": str(res or "unresolved")}

    result = record.get("result") or {}
    qtype = str(result.get("question_type") or q.question_type)

    if qtype == "binary" and result.get("prob_yes") is not None:
        p_yes = float(result["prob_yes"])
        outcome = str(res).lower() in ("yes", "true", "1", "1.0")
        return {
            "status": "resolved",
            "outcome": "yes" if outcome else "no",
            "brier": round(binary_brier_score(p_yes, outcome), 5),
            "log_score": round(binary_log_score(p_yes, outcome), 5),
            "baseline_score": round(binary_baseline_score(p_yes, outcome), 2),
        }

    if qtype == "multiple_choice" and isinstance(result.get("option_probs"), dict):
        probs = {str(k): float(v) for k, v in result["option_probs"].items()}
        outcome_str = str(res)
        return {
            "status": "resolved",
            "outcome": outcome_str,
            "log_score": round(multiclass_log_score(probs, outcome_str), 5),
            "baseline_score": round(multiclass_baseline_score(probs, outcome_str), 2),
        }

    if qtype in ("numeric", "discrete") and isinstance(result.get("quantiles"), dict) and q.scaling is not None:
        qmap = {float(k): float(v) for k, v in result["quantiles"].items()}
        if len(qmap) >= 2:
            cdf = cdf_from_quantiles(qmap, q.scaling)
            return {
                "status": "resolved",
                "outcome": str(res),
                "log_score": round(continuous_log_score(cdf, q.scaling, res), 5),
                "baseline_score": round(continuous_baseline_score(cdf, q.scaling, res), 2),
            }

    return {"status": "unsupported"}


def _mean_or_none(vals: Sequence[float]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


def _extract_official_scores(score_data: dict[str, Any] | None) -> dict[str, float]:
    if not isinstance(score_data, dict):
        return {}
    out: dict[str, float] = {}
    for key in (
        "baseline_score",
        "peer_score",
        "spot_baseline_score",
        "spot_peer_score",
        "coverage",
    ):
        val = score_data.get(key)
        if isinstance(val, (int, float)):
            out[key] = round(float(val), 4)
    return out


def audit_live_submissions(
    log_path: Path,
    *,
    client: MetaculusClient | None = None,
    post_ids: Sequence[int] | None = None,
    limit: int | None = None,
    delay_s: float = 0.35,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Poll Metaculus gently for submitted posts and build a structured tournament scorecard."""
    cli = client or MetaculusClient()
    records = load_live_submissions(log_path)
    if post_ids is not None:
        wanted = {int(pid) for pid in post_ids}
        records = [r for r in records if int(r["post_id"]) in wanted]
    if limit is not None and limit > 0:
        records = records[:limit]

    status_counts: dict[str, int] = {}
    entries: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    by_type_scores: dict[str, dict[str, list[float]]] = {}
    official_buckets: dict[str, list[float]] = {
        "baseline_score": [],
        "peer_score": [],
        "spot_baseline_score": [],
        "spot_peer_score": [],
    }
    local_baselines: list[float] = []
    local_logs: list[float] = []
    binary_briers: list[float] = []

    for idx, rec in enumerate(records):
        if idx > 0 and delay_s > 0.0:
            sleep_fn(delay_s)
        pid = int(rec["post_id"])
        try:
            q = cli.get_post(pid)
        except Exception as exc:
            errors.append({"post_id": pid, "error": f"{type(exc).__name__}: {str(exc)[:180]}"})
            continue

        status_counts[q.status] = status_counts.get(q.status, 0) + 1
        local_sc = compute_local_score(rec, q)
        official_sc = _extract_official_scores(q.my_score_data)
        qtype = q.question_type

        if local_sc.get("status") == "resolved":
            bucket = by_type_scores.setdefault(
                qtype,
                {"local_log": [], "local_baseline": [], "brier": [], "spot_peer": [], "spot_baseline": []},
            )
            if isinstance(local_sc.get("log_score"), (int, float)):
                v = float(local_sc["log_score"])
                local_logs.append(v)
                bucket["local_log"].append(v)
            if isinstance(local_sc.get("baseline_score"), (int, float)):
                v = float(local_sc["baseline_score"])
                local_baselines.append(v)
                bucket["local_baseline"].append(v)
            if isinstance(local_sc.get("brier"), (int, float)):
                v = float(local_sc["brier"])
                binary_briers.append(v)
                bucket["brier"].append(v)
            if "spot_peer_score" in official_sc:
                bucket["spot_peer"].append(official_sc["spot_peer_score"])
            if "spot_baseline_score" in official_sc:
                bucket["spot_baseline"].append(official_sc["spot_baseline_score"])

        for k in official_buckets:
            if k in official_sc:
                official_buckets[k].append(official_sc[k])

        entries.append(
            {
                "post_id": pid,
                "project": rec.get("project_slug") or q.project_slug,
                "type": qtype,
                "status": q.status,
                "resolution": q.resolution,
                "scheduled_resolve_time": q.scheduled_resolve_time,
                "title": q.title,
                "local_score": local_sc,
                "official_score": official_sc or None,
            }
        )

    by_type_summary: dict[str, Any] = {}
    for qtype, b in sorted(by_type_scores.items()):
        by_type_summary[qtype] = {
            "resolved": len(b["local_log"]),
            "mean_local_log": _mean_or_none(b["local_log"]),
            "mean_local_baseline": _mean_or_none(b["local_baseline"]),
            "mean_brier": _mean_or_none(b["brier"]),
            "mean_official_spot_peer": _mean_or_none(b["spot_peer"]),
            "mean_official_spot_baseline": _mean_or_none(b["spot_baseline"]),
        }

    return {
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "total_checked": len(records),
        "fetched": len(entries),
        "errors": errors,
        "status_counts": status_counts,
        "resolved_count": sum(1 for e in entries if e["local_score"].get("status") == "resolved"),
        "aggregate": {
            "mean_local_log": _mean_or_none(local_logs),
            "mean_local_baseline": _mean_or_none(local_baselines),
            "mean_binary_brier": _mean_or_none(binary_briers),
            "official_spot_peer": _mean_or_none(official_buckets["spot_peer_score"]),
            "official_spot_baseline": _mean_or_none(official_buckets["spot_baseline_score"]),
            "official_peer": _mean_or_none(official_buckets["peer_score"]),
            "official_baseline": _mean_or_none(official_buckets["baseline_score"]),
        },
        "by_type": by_type_summary,
        "entries": entries,
    }

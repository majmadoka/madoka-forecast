"""Typed Metaculus API client (supports unauthenticated read-only & bot-token writes)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from madoka_forecast.cdf import QuestionScaling, validate_cdf

API_BASE = "https://www.metaculus.com/api"


def load_dotenv_if_present(env_path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from `.env` into os.environ without overwriting existing vars."""
    candidates = [env_path] if env_path else [Path.cwd() / ".env", Path(__file__).resolve().parents[2] / ".env"]
    for p in candidates:
        if p and p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
            return


@dataclass(frozen=True)
class MetaculusQuestion:
    post_id: int
    question_id: int
    title: str
    question_type: str  # binary | multiple_choice | numeric | discrete | date
    status: str
    open_time: str | None
    scheduled_close_time: str | None
    scheduled_resolve_time: str | None
    resolution: Any
    description: str
    resolution_criteria: str
    fine_print: str
    unit: str
    options: tuple[str, ...]
    scaling: QuestionScaling | None
    project_slug: str | None
    nr_forecasters: int
    community_prediction: dict[str, Any] | None
    has_my_forecast: bool = False

    @classmethod
    def from_post(cls, post: dict[str, Any]) -> "MetaculusQuestion":
        q = post.get("question") or {}
        qtype = str(q.get("type") or "unknown")
        scaling_raw = q.get("scaling") or {}
        scaling = None
        if qtype in ("numeric", "discrete") and scaling_raw.get("range_min") is not None:
            scaling = QuestionScaling.from_api(scaling_raw)

        proj = ((post.get("projects") or {}).get("default_project") or {})
        agg = ((q.get("aggregations") or {}).get("recency_weighted") or {}).get("latest")
        my_fc = (q.get("my_forecasts") or {}).get("latest")

        return cls(
            post_id=int(post["id"]),
            question_id=int(q.get("id") or post["id"]),
            title=str(post.get("title") or q.get("title") or ""),
            question_type=qtype,
            status=str(q.get("status") or post.get("status") or "unknown"),
            open_time=q.get("open_time") or post.get("open_time"),
            scheduled_close_time=q.get("scheduled_close_time") or post.get("scheduled_close_time"),
            scheduled_resolve_time=q.get("scheduled_resolve_time") or post.get("scheduled_resolve_time"),
            resolution=q.get("resolution"),
            description=str(q.get("description") or ""),
            resolution_criteria=str(q.get("resolution_criteria") or ""),
            fine_print=str(q.get("fine_print") or ""),
            unit=str(q.get("unit") or ""),
            options=tuple(str(o) for o in (q.get("options") or [])),
            scaling=scaling,
            project_slug=proj.get("slug"),
            nr_forecasters=int(post.get("nr_forecasters") or 0),
            community_prediction=agg if isinstance(agg, dict) else None,
            has_my_forecast=bool(my_fc),
        )


def normalize_mc_probs(
    probs: Mapping[str, float],
    options: Sequence[str],
    *,
    floor: float = 0.002,
) -> dict[str, float]:
    """Validate & normalize multiple-choice probabilities to sum to 1.0 with tail floor."""
    if not options:
        raise ValueError("Empty options list")
    raw: dict[str, float] = {}
    for opt in options:
        v = float(probs.get(opt, 0.0))
        raw[opt] = max(v, 0.0)
    total = sum(raw.values())
    if total <= 0.0:
        raise ValueError("Multiple-choice probabilities sum to 0")
    # Apply floor and renormalize
    n = len(options)
    eff_floor = min(floor, 0.5 / n)
    rem = 1.0 - eff_floor * n
    norm = {opt: round(eff_floor + rem * (raw[opt] / total), 6) for opt in options}
    # Fix rounding drift on largest option so sum is exact 1.0
    drift = round(1.0 - sum(norm.values()), 6)
    top_opt = max(options, key=lambda o: norm[o])
    norm[top_opt] = round(norm[top_opt] + drift, 6)
    return norm


class MetaculusClient:
    def __init__(self, token: str | None = None, *, timeout: int = 25) -> None:
        load_dotenv_if_present()
        self.token = token or os.environ.get("METACULUS_TOKEN")
        self.timeout = timeout

    def _headers(self, *, json_body: bool = False) -> dict[str, str]:
        h = {"User-Agent": "madoka-forecast/0.2 (+https://github.com/majmadoka)"}
        if self.token:
            h["Authorization"] = f"Token {self.token}"
        if json_body:
            h["Content-Type"] = "application/json"
        return h

    def _request(
        self,
        method: str,
        path: str,
        payload: Any = None,
        *,
        retries: int = 3,
    ) -> dict[str, Any]:
        url = path if path.startswith("http") else f"{API_BASE}{path}"
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        last_err: Exception | None = None
        for attempt in range(retries):
            req = urllib.request.Request(
                url,
                data=data,
                headers=self._headers(json_body=data is not None),
                method=method,
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8")
                    return json.loads(raw) if raw.strip() else {}
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                if attempt + 1 < retries:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                raise
        assert last_err is not None
        raise last_err

    def me(self) -> dict[str, Any]:
        return self._request("GET", "/users/me/")

    def get_post(self, post_id: int) -> MetaculusQuestion:
        raw = self._request("GET", f"/posts/{post_id}/")
        return MetaculusQuestion.from_post(raw)

    def list_posts(
        self,
        *,
        tournament: str | int | None = None,
        statuses: str = "open",
        limit: int = 50,
        order_by: str = "-published_at",
        search: str | None = None,
    ) -> list[MetaculusQuestion]:
        params: dict[str, Any] = {
            "limit": limit,
            "statuses": statuses,
            "order_by": order_by,
        }
        if tournament is not None:
            params["tournaments"] = str(tournament)
        if search:
            params["search"] = search
        qs = urllib.parse.urlencode(params)
        data = self._request("GET", f"/posts/?{qs}")
        out: list[MetaculusQuestion] = []
        for p in data.get("results") or []:
            if p.get("question"):
                out.append(MetaculusQuestion.from_post(p))
        return out

    def submit_binary(self, question_id: int, prob_yes: float, *, dry_run: bool = True) -> dict[str, Any]:
        p = min(0.995, max(0.005, float(prob_yes)))
        body = {
            "question": question_id,
            "probability_yes": round(p, 4),
            "probability_yes_per_category": None,
            "continuous_cdf": None,
        }
        if dry_run:
            return {"dry_run": True, "payload": [body]}
        if not self.token:
            raise RuntimeError("METACULUS_TOKEN required for live submission")
        return self._request("POST", "/questions/forecast/", [body])

    def submit_multiple_choice(
        self,
        question: MetaculusQuestion,
        probs: Mapping[str, float],
        *,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        norm = normalize_mc_probs(probs, question.options)
        body = {
            "question": question.question_id,
            "probability_yes": None,
            "probability_yes_per_category": norm,
            "continuous_cdf": None,
        }
        if dry_run:
            return {"dry_run": True, "payload": [body]}
        if not self.token:
            raise RuntimeError("METACULUS_TOKEN required for live submission")
        return self._request("POST", "/questions/forecast/", [body])

    def submit_cdf(
        self,
        question: MetaculusQuestion,
        cdf: Sequence[float],
        *,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        if question.scaling is None:
            raise ValueError(f"Question {question.question_id} has no continuous/discrete scaling")
        errs = validate_cdf(cdf, question.scaling)
        if errs:
            raise ValueError(f"Invalid Metaculus CDF: {errs}")
        body = {
            "question": question.question_id,
            "probability_yes": None,
            "probability_yes_per_category": None,
            "continuous_cdf": [round(float(x), 7) for x in cdf],
        }
        if dry_run:
            return {"dry_run": True, "cdf_len": len(cdf), "endpoints": (cdf[0], cdf[-1])}
        if not self.token:
            raise RuntimeError("METACULUS_TOKEN required for live submission")
        return self._request("POST", "/questions/forecast/", [body])

    def post_private_comment(
        self, post_id: int, markdown_text: str, *, dry_run: bool = True
    ) -> dict[str, Any]:
        body = {
            "on_post": post_id,
            "text": markdown_text,
            "is_private": True,
            "included_forecast": True,
        }
        if dry_run:
            return {"dry_run": True, "post_id": post_id, "chars": len(markdown_text)}
        if not self.token:
            raise RuntimeError("METACULUS_TOKEN required to post comments")
        return self._request("POST", "/comments/create/", body)

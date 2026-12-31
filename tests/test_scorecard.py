"""Unit tests for the live tournament scorecard & proper scoring aggregation."""

import json
import math
from pathlib import Path

from madoka_forecast.cdf import QuestionScaling
from madoka_forecast.metaculus import MetaculusQuestion
from madoka_forecast.scorecard import audit_live_submissions, load_live_submissions


class _FakeClient:
    def __init__(self, posts: dict[int, MetaculusQuestion]) -> None:
        self._posts = posts

    def get_post(self, post_id: int) -> MetaculusQuestion:
        return self._posts[post_id]


def test_scorecard_aggregates_all_question_types(tmp_path: Path):
    log = tmp_path / "live_submissions.jsonl"
    records = [
        # Older duplicate of post 101 (should be superseded by later line)
        {"post_id": 101, "project_slug": "minibench", "result": {"question_type": "binary", "prob_yes": 0.5}},
        {"post_id": 101, "project_slug": "minibench", "result": {"question_type": "binary", "prob_yes": 0.8}},
        {
            "post_id": 102,
            "project_slug": "minibench",
            "result": {"question_type": "multiple_choice", "option_probs": {"A": 0.7, "B": 0.2, "C": 0.1}},
        },
        {
            "post_id": 103,
            "project_slug": "minibench",
            "result": {
                "question_type": "numeric",
                "quantiles": {"0.05": 35.0, "0.2": 44.0, "0.5": 50.0, "0.8": 56.0, "0.95": 65.0},
            },
        },
        {"post_id": 104, "project_slug": "minibench", "result": {"question_type": "binary", "prob_yes": 0.4}},
    ]
    log.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    loaded = load_live_submissions(log)
    assert [r["post_id"] for r in loaded] == [101, 102, 103, 104]
    assert loaded[0]["result"]["prob_yes"] == 0.8

    posts = {
        101: MetaculusQuestion(
            post_id=101, question_id=1001, title="Bin Q", question_type="binary",
            status="resolved", open_time=None, scheduled_close_time=None, scheduled_resolve_time=None,
            resolution="yes", description="", resolution_criteria="", fine_print="",
            unit="", options=(), scaling=None, project_slug="minibench", nr_forecasters=50,
            community_prediction=None, has_my_forecast=True,
            my_score_data={"spot_peer_score": 12.5, "spot_baseline_score": 67.8},
        ),
        102: MetaculusQuestion(
            post_id=102, question_id=1002, title="MC Q", question_type="multiple_choice",
            status="resolved", open_time=None, scheduled_close_time=None, scheduled_resolve_time=None,
            resolution="A", description="", resolution_criteria="", fine_print="",
            unit="", options=("A", "B", "C"), scaling=None, project_slug="minibench", nr_forecasters=50,
            community_prediction=None, has_my_forecast=True,
            my_score_data={"spot_peer_score": 18.0, "spot_baseline_score": 67.5},
        ),
        103: MetaculusQuestion(
            post_id=103, question_id=1003, title="Num Q", question_type="numeric",
            status="resolved", open_time=None, scheduled_close_time=None, scheduled_resolve_time=None,
            resolution=51.0, description="", resolution_criteria="", fine_print="",
            unit="", options=(), scaling=QuestionScaling(0.0, 100.0, True, True, 200),
            project_slug="minibench", nr_forecasters=50, community_prediction=None, has_my_forecast=True,
            my_score_data={"spot_peer_score": 9.5, "spot_baseline_score": 110.0},
        ),
        104: MetaculusQuestion(
            post_id=104, question_id=1004, title="Pending Q", question_type="binary",
            status="closed", open_time=None, scheduled_close_time=None, scheduled_resolve_time=None,
            resolution=None, description="", resolution_criteria="", fine_print="",
            unit="", options=(), scaling=None, project_slug="minibench", nr_forecasters=50,
            community_prediction=None, has_my_forecast=True, my_score_data=None,
        ),
    }

    sleeps: list[float] = []
    report = audit_live_submissions(
        log,
        client=_FakeClient(posts),  # type: ignore[arg-type]
        delay_s=0.25,
        sleep_fn=sleeps.append,
    )
    assert len(sleeps) == 3  # gentle pacing between 4 calls
    assert report["total_checked"] == 4
    assert report["resolved_count"] == 3
    assert report["status_counts"] == {"resolved": 3, "closed": 1}
    assert math.isclose(report["aggregate"]["mean_binary_brier"], 0.04, abs_tol=1e-4)
    assert math.isclose(report["aggregate"]["official_spot_peer"], (12.5 + 18.0 + 9.5) / 3, abs_tol=1e-3)
    assert set(report["by_type"].keys()) == {"binary", "multiple_choice", "numeric"}
    assert report["by_type"]["numeric"]["mean_local_baseline"] > 100.0

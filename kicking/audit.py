"""Independently reconcile the public JSON/CSV, rule thresholds and model identity."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from course_evaluation.protocol import evaluation_plan
from course_evaluation.runner import _checkpoint_identity
from evaluate_q1 import fixed_cases


def audit(report, checkpoint=None):
    doc = json.loads(report.read_text())
    rows = doc["episodes"]
    with report.with_suffix(".csv").open(newline="") as f:
        flat = list(csv.DictReader(f))
    assert doc["mode"] == "self_assessment" and doc["task"] == "kicking"
    assert len(rows) == len(flat) == 40
    digest = doc["checkpoint"]["checkpoint_sha256"]
    if checkpoint is not None:
        assert digest == _checkpoint_identity(checkpoint)["checkpoint_sha256"]
    cases = fixed_cases()
    for i, (row, line, plan) in enumerate(
        zip(rows, flat, evaluation_plan(task="kicking"), strict=True)
    ):
        assert row["episode"] == i and row["seed"] == plan["seed"]
        assert row["checkpoint"] == doc["checkpoint"]
        assert row.get("status") != "invalid", row.get("failure_reason")
        for k, v in row.items():
            if isinstance(v, (dict, list)):
                assert json.loads(line[k]) == v
            else:
                assert line[k] == ("" if v is None else str(v)), (i, k)
        init = row["initial_conditions"]
        for key in ("position_offset_xy_m", "yaw_offset_deg"):
            assert init[key] == plan[key]
        for key in ("distance", "heading_degrees", "ball_xy"):
            assert init["base_case"][key] == json.loads(json.dumps(cases[i % len(cases)][key]))
        touched = row["first_touch_s"] is not None
        advance = row["post_touch_progress_m"]
        effective = touched and advance >= 0.2
        won = (
            row["terminal_cause"] == "goal"
            and touched
            and advance >= 0.1
            and row["steps"] * 0.002 - row["first_touch_s"] >= 1.0
            and not row["fall"]
        )
        assert won == row["success"] == row["verified_success"]
        assert effective == row["effective_kick"]
        assert row["progress"] == (1.0 if won else 0.75 if effective else 0.5 if touched else 0.0)
        assert sum(row[k] for k in ("goal", "timeout", "fall", "out_of_bounds")) == 1
        assert row["completion_time_s"] == (row["steps"] * 0.002 if won else None)
    totals = doc["overall"]
    successes = sum(r["success"] for r in rows)
    progress = sum(r["progress"] for r in rows) / 40
    assert successes == totals["successes"] == totals["successful_completion_time_count"]
    assert totals["mean_progress"] == progress
    assert abs(doc["task_score_out_of_15"] - (10 * (successes / 40) + 5 * progress)) < 1e-9
    for name, count in totals["event_counts"].items():
        assert count == sum(r[name] for r in rows)
    print(
        report,
        "verified:",
        successes,
        "progress:",
        progress,
        "score:",
        doc["task_score_out_of_15"],
        "causes:",
        dict(Counter(r["terminal_cause"] for r in rows)),
    )
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    p.add_argument("--checkpoint", type=Path)
    args = p.parse_args()
    audit(args.report, args.checkpoint)

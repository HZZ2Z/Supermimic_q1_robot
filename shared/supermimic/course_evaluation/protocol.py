"""MohismLab course evaluation v3 protocol (a16664c), under the root LICENSE."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Iterable

DEFAULT_EPISODES = 40
MAX_EPISODES = 40
DEFAULT_POSITION_JITTER_M = 0.05
DEFAULT_YAW_JITTER_DEG = 5.0
NOMINAL_SEED_START = 20261103
PROTOCOL_VERSION = "q1-course-evaluation-v3"


def evaluation_plan(*, task: str, episodes: int = DEFAULT_EPISODES) -> list[dict]:
    """Build the public nominal plan from the repository's fixed seed sequence."""
    import numpy as np

    if episodes <= 0 or episodes > MAX_EPISODES:
        raise ValueError("Evaluation episode count must be between 1 and 40")

    plan = []
    for index in range(episodes):
        seed = NOMINAL_SEED_START + index
        rng = np.random.default_rng(seed)
        angle = rng.uniform(0.0, 2.0 * math.pi)
        radius = DEFAULT_POSITION_JITTER_M * math.sqrt(float(rng.random()))
        offset_xy = [radius * math.cos(angle), radius * math.sin(angle)]
        yaw = float(rng.uniform(-DEFAULT_YAW_JITTER_DEG, DEFAULT_YAW_JITTER_DEG))
        plan.append({
            "task": task,
            "episode": index,
            "case_id": "nominal-base",
            "seed": seed,
            "position_offset_xy_m": offset_xy,
            "yaw_offset_deg": yaw,
        })
    return plan


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    """Return a two-sided 95% Wilson score interval for a binomial rate."""
    if total <= 0:
        return None
    if successes < 0 or successes > total:
        raise ValueError("successes must be between 0 and total")
    rate = successes / total
    denominator = 1.0 + z * z / total
    center = (rate + z * z / (2.0 * total)) / denominator
    radius = z * math.sqrt(rate * (1.0 - rate) / total + z * z / (4.0 * total * total)) / denominator
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _group_summary(rows: list[dict]) -> dict:
    total = len(rows)
    successes = sum(bool(row.get("success")) for row in rows)
    progress = [float(row.get("progress", 0.0)) for row in rows]
    times = [float(row["completion_time_s"]) for row in rows
             if row.get("success") and row.get("completion_time_s") is not None]
    causes: dict[str, int] = {}
    for row in rows:
        cause = None if row.get("success") else (row.get("failure_reason") or row.get("terminal_cause"))
        if cause:
            causes[str(cause)] = causes.get(str(cause), 0) + 1
    boolean_metrics = (
        "verified_success", "effective_kick", "goal", "fall", "timeout",
        "out_of_bounds", "pole_collision",
    )
    event_counts = {
        key: sum(bool(row.get(key, False)) for row in rows)
        for key in boolean_metrics if any(key in row for row in rows)
    }
    mean_metrics = (
        "poles_correctly_passed", "endpoint_distance_m", "root_xy_rmse_m",
        "post_touch_progress_m", "max_goal_progress_m",
    )
    diagnostic_means = {}
    for key in mean_metrics:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        if values:
            diagnostic_means[key] = sum(values) / len(values)
    return {
        "episodes": total,
        "successes": successes,
        "success_rate": successes / total if total else 0.0,
        "success_rate_ci95_wilson": wilson_interval(successes, total),
        "mean_progress": sum(progress) / total if total else 0.0,
        "successful_completion_time_count": len(times),
        "mean_successful_completion_time_s": sum(times) / len(times) if times else None,
        "failure_causes": causes,
        "event_counts": event_counts,
        "diagnostic_means": diagnostic_means,
    }


def summarize(rows: Iterable[dict], *, task: str, mode: str, checkpoint: dict) -> dict:
    rows = [dict(row) for row in rows]
    if any(row.get("task") != task for row in rows):
        raise ValueError("Cannot summarize rows from a different task")
    overall = _group_summary(rows)
    score = 10.0 * overall["success_rate"] + 5.0 * overall["mean_progress"]
    return {
        "protocol": PROTOCOL_VERSION,
        "task": task,
        "mode": mode,
        "checkpoint": checkpoint,
        "statistics_method": "Wilson 95% score interval",
        "overall": overall,
        "task_score_out_of_15": score,
        "episodes": rows,
    }


def write_reports(result: dict, output: Path) -> tuple[Path, Path]:
    """Write a full JSON report and a flat per-episode CSV."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    csv_path = output.with_suffix(".csv")
    rows = result.get("episodes", [])
    keys = sorted({key for row in rows for key in row})
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})
    return output, csv_path

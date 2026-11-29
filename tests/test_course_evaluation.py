import json
import math

import numpy as np
import pytest

from course_evaluation.protocol import evaluation_plan, summarize, write_reports
from course_evaluation.runner import _poles_correctly_passed, format_console_report


def test_v3_plan_uses_fixed_seeds_and_bounded_offsets():
    plan = evaluation_plan(task="pole-weaving")
    assert [row["seed"] for row in plan] == list(range(20261103, 20261143))
    assert plan[:3] == evaluation_plan(task="pole-weaving", episodes=3)
    assert all(math.hypot(*row["position_offset_xy_m"]) <= 0.05 for row in plan)
    assert all(abs(row["yaw_offset_deg"]) <= 5 for row in plan)
    with pytest.raises(ValueError):
        evaluation_plan(task="pole-weaving", episodes=41)


def test_v3_progress_stops_at_first_wrong_side():
    poles = np.array([[0., 0.], [1., 0.], [2., 0.]])
    roots = np.array([[-.5, 0.], [.1, .2], [1.1, -.2], [2.1, .2]])
    assert _poles_correctly_passed(roots, poles) == 3
    roots[2, 1] = .2
    assert _poles_correctly_passed(roots, poles) == 1

    rounded_to_float32 = np.array([[0.04, 0.2]], dtype=np.float32)
    assert _poles_correctly_passed(rounded_to_float32, poles) == 0


def test_v3_summary_counts_failures_and_exports_chinese_result(tmp_path):
    task = "pole-weaving"
    rows = [
        {"task": task, "seed": 20261103, "success": True, "progress": 1., "completion_time_s": 13.5},
        {"task": task, "seed": 20261104, "success": False, "progress": 1/3, "failure_reason": "pole_collision"},
        {"task": task, "seed": 20261105, "success": False, "progress": 0., "status": "invalid",
         "failure_reason": "invalid reset"},
    ]
    result = summarize(rows, task=task, mode="diagnostic", checkpoint={"checkpoint_path": "best.pt"})
    assert result["overall"]["success_rate"] == pytest.approx(1/3)
    assert result["overall"]["mean_progress"] == pytest.approx(4/9)
    assert result["task_score_out_of_15"] == pytest.approx(10/3 + 5*4/9)
    assert result["overall"]["mean_successful_completion_time_s"] == 13.5
    json_path, csv_path = write_reports(result, tmp_path / "report.json")
    assert json.loads(json_path.read_text())["episodes"] == rows
    assert len(csv_path.read_text().splitlines()) == 4
    assert "诊断" in format_console_report(result, json_path, csv_path)

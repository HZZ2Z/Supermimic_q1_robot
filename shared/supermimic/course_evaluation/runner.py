"""Pole-weaving adapter for the MohismLab course evaluation v3."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

from pole_task.inference import load_pole_actor
from pole_task.source_environment import SOURCE_CONTROL_DT, SourcePoleEnvironment
from pole_task.source_playback import load_course_bundle
from pole_task.source_runtime import run_source_episode

from .protocol import (
    DEFAULT_EPISODES,
    DEFAULT_POSITION_JITTER_M,
    DEFAULT_YAW_JITTER_DEG,
    evaluation_plan,
    summarize,
    write_reports,
)

UPSTREAM_REVISION = "a16664cc2ff785dac42943b9ce3b55958f51cd3d"


class _PerturbedStart(SourcePoleEnvironment):
    def __init__(self, case, scene_path, robot, plan_row):
        self.offset = np.asarray(plan_row["position_offset_xy_m"], dtype=np.float64)
        self.yaw = np.deg2rad(plan_row["yaw_offset_deg"])
        super().__init__(case, scene_path, robot, seed=plan_row["seed"])

    def reset(self, frame: int = 0):
        super().reset(frame)
        self.data.qpos[self.root_q : self.root_q + 2] += self.offset
        half = self.yaw / 2.0
        cosine, sine = np.cos(half), np.sin(half)
        quat = self.data.qpos[self.root_q + 3 : self.root_q + 7]
        qw, qx, qy, qz = quat
        quat[:] = (qw * cosine - qz * sine, qx * cosine - qy * sine,
                   qy * cosine + qx * sine, qz * cosine + qw * sine)
        mujoco.mj_forward(self.model, self.data)
        return self.state()


def _poles_correctly_passed(roots: np.ndarray, poles_xy: np.ndarray, clearance_m: float = 0.04) -> int:
    """Count sequential pole crossings on alternating registered sides."""
    roots = np.asarray(roots, dtype=np.float64).reshape(-1, 2)
    poles_xy = np.asarray(poles_xy, dtype=np.float64).reshape(-1, 2)
    sides = (1.0, -1.0, 1.0)
    passed = 0
    for index, pole in enumerate(poles_xy):
        crossing = np.flatnonzero(roots[:, 0] >= float(pole[0]) + clearance_m)
        if not len(crossing):
            break
        root = roots[int(crossing[0])]
        if sides[index % len(sides)] * (root[1] - float(pole[1])) > clearance_m:
            passed += 1
        else:
            break
    return passed


def evaluate_pole(checkpoint: Path, plan: list[dict], *, device: str, output: Path) -> tuple[list[dict], dict]:
    actor, loaded = load_pole_actor(checkpoint, device)
    identity = {key: loaded[key] for key in (
        "checkpoint_sha256", "checkpoint_format", "source_revision",
        "source_warmup_checkpoint_sha256", "data_manifest_sha256", "robot_xml_sha256",
    )}
    identity["checkpoint_path"] = str(checkpoint)
    output_dir = output.parent / "pole-references"
    robot, motions, cases, _ = load_course_bundle(reference_dir=output_dir, device=device)
    case = cases["nominal-01"]
    clip = next(i for i, motion in enumerate(motions.cases) if motion.identity == case.identity)
    scene_path = output_dir / "course-evaluation.xml"
    rows = []
    started_at = time.monotonic()
    total = len(plan)
    print(f"开始绕杆测评，共 {total} 回合。", file=sys.stderr, flush=True)
    for plan_row in plan:
        result = {
            "task": plan_row["task"],
            "case_id": plan_row["case_id"],
            "seed": plan_row["seed"],
            "episode": plan_row["episode"],
            "checkpoint": identity,
            "initial_conditions": {
                "base_case": case.case_id,
                "position_offset_xy_m": plan_row["position_offset_xy_m"],
                "yaw_offset_deg": plan_row["yaw_offset_deg"],
            },
        }
        try:
            environment = _PerturbedStart(case, scene_path, robot, plan_row)
            episode = run_source_episode(
                actor, robot, motions, case, clip, scene_path, environment=environment,
                start_frame=0, seed=plan_row["seed"], device=device,
            )
            metrics = episode.result
            passed = _poles_correctly_passed(episode.states[:, :2], case.poles_xy)
            # Course v3 grades route success. The project's slip thresholds apply in its own evaluator.
            success = metrics["route_success"]
            result.update({key: metrics[key] for key in (
                "reference_id", "steps", "endpoint_distance_m", "route_completed",
                "pole_collision", "pole_contacts", "fall", "root_xy_rmse_m",
            )})
            result.update(
                success=success, poles_correctly_passed=passed, progress=passed / 3.0,
                completion_time_s=episode.steps * SOURCE_CONTROL_DT if success else None,
                failure_reason=None if success else (
                    "pole_collision" if metrics["pole_collision"] else
                    "fall" if metrics["fall"] else "route_incomplete"
                ),
            )
        except Exception as exc:
            result.update(
                success=False, progress=0.0, status="invalid",
                failure_reason=f"{type(exc).__name__}: {exc}", completion_time_s=None,
            )
        rows.append(result)
        completed = len(rows)
        width = 24
        filled = round(width * completed / total)
        bar = "█" * filled + "░" * (width - filled)
        print(
            f"\r绕杆 测评 [{bar}] {completed}/{total}  已用时 {time.monotonic() - started_at:.0f}s",
            end="\n" if completed == total else "", file=sys.stderr, flush=True,
        )
    return rows, identity


def format_console_report(result: dict, json_path: Path, csv_path: Path) -> str:
    summary = result["overall"]
    first, last = result["episodes"][0]["seed"], result["episodes"][-1]["seed"]
    low, high = summary["success_rate_ci95_wilson"]
    count = summary["episodes"]
    number_done = summary["successful_completion_time_count"]
    time_s = summary["mean_successful_completion_time_s"]
    completion_time = f"{time_s:.1f} s" if time_s is not None else "N/A"
    counts, means = summary["event_counts"], summary["diagnostic_means"]
    mode = "正式自评" if result["mode"] == "self_assessment" else "诊断"
    return "\n".join([
        f"Q1 测评报告 · S 型绕杆（{mode}）",
        f"Checkpoint  {Path(result['checkpoint']['checkpoint_path']).name}  |  回合 {count}  |  种子 {first}–{last}",
        f"成功率  {100 * summary['success_rate']:.1f}% ({summary['successes']}/{count})  |  Wilson 95% CI {100 * low:.1f}%–{100 * high:.1f}%",
        f"平均进度  {summary['mean_progress']:.2f} / 1.00  |  任务得分 {result['task_score_out_of_15']:.1f} / 15",
        f"平均完成时间  {completion_time}（成功回合 {number_done}）",
        f"正确通过杆数  {means.get('poles_correctly_passed', 0):.2f} / 3  |  碰撞 {counts.get('pole_collision', 0)}/{count}  |  摔倒 {counts.get('fall', 0)}/{count}",
        f"终点误差  {means.get('endpoint_distance_m', 0):.3f} m  |  轨迹 RMSE {means.get('root_xy_rmse_m', 0):.3f} m",
        f"JSON  {json_path}",
        f"CSV   {csv_path}",
    ])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("pole-weaving",), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        plan = evaluation_plan(task=args.task, episodes=args.episodes)
    except ValueError as exc:
        parser.error(str(exc))
    rows, identity = evaluate_pole(args.checkpoint, plan, device=args.device, output=args.output)
    mode = "self_assessment" if args.episodes == DEFAULT_EPISODES else "diagnostic"
    result = summarize(rows, task=args.task, mode=mode, checkpoint=identity)
    result["upstream_revision"] = UPSTREAM_REVISION
    result["config"] = {
        "episodes": args.episodes,
        "position_jitter_m": DEFAULT_POSITION_JITTER_M,
        "yaw_jitter_deg": DEFAULT_YAW_JITTER_DEG,
        "duration_s": None,
        "device": args.device,
    }
    json_path, csv_path = write_reports(result, args.output)
    print(format_console_report(result, json_path, csv_path))
    return 0

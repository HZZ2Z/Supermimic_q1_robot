"""Versioned arm-motion experiment settings and physical-rollout diagnostics."""

from __future__ import annotations

import math

import numpy as np
import torch

from supermimic.robot import quat_apply, quat_inverse
from supermimic.reward_tuning import RewardTuningCfg, arm_velocity_errors


def arm_swing_settings(config: dict | None = None) -> dict:
    config = config or {}
    flags = {}
    for name in ("arm_reference_inputs", "continue_after_push", "arm_swing_guard"):
        value = config.get(name, False)
        if not isinstance(value, bool):
            raise ValueError(f"{name} must be a boolean")
        flags[name] = value
    scales = config.get("arm_velocity_scales", RewardTuningCfg().arm_velocity_scales)
    tuning = RewardTuningCfg(arm_velocity_scales=scales)
    return {"version": 1, **flags, "arm_velocity_scales": list(tuning.arm_velocity_scales)}


def configure_arm_actor(actor, robot, config: dict) -> dict:
    settings = arm_swing_settings(config)
    if settings["arm_reference_inputs"]:
        actor.enable_arm_reference(robot, settings["arm_velocity_scales"])
    return settings


def arm_motion_metrics(robot, states, targets, tuning: RewardTuningCfg) -> dict:
    """Measure clean simulated joints, never the policy's noisy observations."""
    states, targets = torch.as_tensor(states), torch.as_tensor(targets)
    error = arm_velocity_errors(robot, states, targets, tuning).double().numpy()
    nrmse = np.sqrt(np.mean(error**2, axis=(0, 2)))
    pitch = [robot.joint_names.index(f"{side}_shoulder_pitch_joint")
             for side in ("left", "right")]
    result = {
        "arm_velocity_nrmse": nrmse.tolist(),
        "arm_velocity_joint_nrmse": np.sqrt(np.mean(error**2, axis=0)).tolist(),
        "arm_velocity_worst_nrmse": float(nrmse.max()),
    }
    still, amplitude, correlation = [], [], []
    for j in pitch:
        q, ref_q = states[:, 7 + j].numpy(), targets[:, 7 + j].numpy()
        v, ref_v = states[:, 35 + j].numpy(), targets[:, 35 + j].numpy()
        moving = np.abs(ref_v) > 0.2
        still.append(float(np.mean(np.abs(v[moving]) < 0.1)) if moving.any() else None)
        amplitude.append(float(q.std() / ref_q.std()) if ref_q.std() > 1e-6 else None)
        correlation.append(float(np.corrcoef(v, ref_v)[0, 1])
                           if min(v.std(), ref_v.std()) > 1e-6 else None)
    result.update(arm_pitch_still_fraction=still, arm_pitch_amplitude_ratio=amplitude,
                  arm_pitch_velocity_correlation=correlation)
    return result


@torch.no_grad()
def arm_coordination_metrics(robot, states, targets) -> dict:
    """Per-side trajectory diagnostics in torso coordinates, for S5 evaluation."""
    def geometry(trajectory):
        pos, rotations, _, _ = robot.kinematics(trajectory)
        torso_inverse = quat_inverse(rotations[:, robot.model.body("torso_link").id])
        wrists, ankles, elevations = [], [], []
        for side in ("left", "right"):
            def relative(distal, proximal):
                end = robot.model.body(f"{side}_{distal}_link").id
                start = robot.model.body(f"{side}_{proximal}_link").id
                return quat_apply(torso_inverse, pos[:, end] - pos[:, start])

            wrists.append(relative("wrist_yaw", "shoulder_roll")[:, 0])
            ankles.append(relative("ankle_roll", "hip_pitch")[:, 0])
            arm = relative("elbow", "shoulder_roll")
            elevations.append(torch.atan2(arm[:, :2].norm(dim=1), -arm[:, 2]).rad2deg())
        return [torch.stack(values, dim=1) for values in (wrists, ankles, elevations)]

    w, a, e = geometry(states)
    wr, ar, er = geometry(targets)
    def centered_error(actual, reference):
        error = actual - reference
        return (error - error.mean(0)) / reference.std(0, unbiased=False).clamp_min(.01)
    relative_error = centered_error(w, wr) - centered_error(a, ar).flip(-1)
    return {"arm_leg_error": relative_error.square().mean(0).sqrt().tolist(),
            "upper_arm_extra10_fraction": ((e - er) > 10).float().mean(0).tolist()}


def arm_selection_score(reports: dict) -> float:
    values = [row["arm_velocity_worst_nrmse"] for row in reports.values()]
    if not values or not all(math.isfinite(value) for value in values):
        return float("inf")
    return sum(values) / len(values)


def update_regression_guard(state: dict, reports: dict, *, actor_stage: bool) -> list[str]:
    """Stop after three new failures in a case previously completed twice."""
    failures = []
    for case, row in reports.items():
        entry = state.setdefault(case, {"passes": 0, "stable": False, "failures": 0})
        completed = (row.get("route_completed", False)
                     and not row.get("fall", False) and not row.get("pole_collision", False))
        entry["passes"] = entry["passes"] + 1 if completed else 0
        entry["stable"] = entry["stable"] or entry["passes"] >= 2
        entry["failures"] = (entry["failures"] + 1
                             if actor_stage and entry["stable"] and not completed else 0)
        if entry["failures"] >= 3:
            failures.append(case)
    return failures

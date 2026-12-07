"""Pelvis roll is the roll component of a ZYX rotation in the robot's world frame."""
import numpy as np
import torch


def pelvis_roll(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2*(w*x + y*z), w*w - x*x - y*y + z*z)


def roll_error(q, reference):
    difference = pelvis_roll(q) - pelvis_roll(reference)
    return torch.atan2(difference.sin(), difference.cos())


def gait_metrics(episode, robot):
    # Match the B-900 audit by skipping the first 0.5 s of each fixed-start rollout.
    q = episode.states[25:, :29].astype(np.float64)
    if len(q) < 2:
        return {"gait": None}
    ref = episode.case.qpos[episode.start_frame+25:episode.start_frame+25+len(q)]
    hips = [7 + robot.joint_names.index(side+"_hip_yaw_joint") for side in ("left", "right")]
    row = {}
    for prefix, poses in (("actual", q), ("reference", ref)):
        roll = torch.rad2deg(pelvis_roll(torch.as_tensor(poses[:, 3:7]))).numpy()
        row[prefix+"_roll_span_deg"] = float(np.diff(np.percentile(roll, [5, 95]))[0])
        speeds = np.rad2deg(np.diff(poses[:, hips], axis=0)) / .02
        row[prefix+"_hip_yaw_speed_rms_deg_s"] = np.sqrt(np.mean(speeds**2, axis=0)).tolist()
    error = roll_error(torch.as_tensor(q[:, 3:7]), torch.as_tensor(ref[:, 3:7]))
    row["roll_error_rms_deg"] = float(torch.rad2deg(error.square().mean().sqrt()))
    return {"gait": row}


def gait_rank(rank, reports, baseline_slip):
    """On passing runs, retain low slip before choosing the closest reference motion."""
    selected = [reports[k]["gait"] for k in ("nominal-01", "straight")]
    if not rank[0] or rank[1] != 8 or any(r is None for r in selected):
        return (*rank[:2], 0, 0., 0., *rank[2:])
    slip_ok = all(np.mean([r[k] for r in reports.values()]) <= 1.10 * limit
                  for k, limit in baseline_slip.items())
    span_gap = np.mean([abs(r["actual_roll_span_deg"] - r["reference_roll_span_deg"]) for r in selected])
    speed_gap = np.mean([np.abs(np.subtract(r["actual_hip_yaw_speed_rms_deg_s"],
                                            r["reference_hip_yaw_speed_rms_deg_s"])) for r in selected])
    return (*rank[:2], int(slip_ok), -float(span_gap), -float(speed_gap), *rank[2:])


def smaller_roll_on_both_routes(reports, baseline):
    """Compare complete, phase-matched trajectories to the same parent checkpoint."""
    for case in ("nominal-01", "straight"):
        row, parent = reports[case], baseline[case]
        if not row["route_success"] or row["steps"] != parent["steps"] or row["gait"] is None:
            return False
        if not row["gait"]["actual_roll_span_deg"] < parent["gait"]["actual_roll_span_deg"] - 1e-6:
            return False
    return True

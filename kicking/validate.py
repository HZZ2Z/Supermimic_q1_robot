"""Validation on separate rollouts. The public evaluation seeds are never used here."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml
from course_evaluation.runner import _kicking_episode
from expert.runtime import ROOT
from q1_soccer.play import StudentPlayback

from .policy import actor, export


def cases():
    rng = np.random.default_rng(55831)
    result = []
    for i, dist in enumerate((0.4, 0.8, 1.5, 3.0)):
        for j, heading in enumerate((-60.0, 0.0, 60.0)):
            idx = 3 * i + j
            side = (-1) ** idx
            base = dict(distance=dist, heading_degrees=heading, ball_xy=[0.83 * side, 0.59 * side])
            row = dict(
                case_id=f"D{i + 1}H{j + 1}",
                seed=663300 + idx,
                position_offset_xy_m=rng.uniform(-0.033, 0.033, 2).tolist(),
                yaw_offset_deg=float(rng.uniform(-5, 5)),
            )
            result.append((base, row))
    return result


def package(source, dest):
    state = torch.load(source, weights_only=True, map_location="cpu")
    learned = actor()
    learned.load_state_dict(state["pi"])
    cfg = yaml.safe_load((ROOT / "configs/Q1.yaml").read_text())
    export(
        learned.eval(),
        cfg,
        dest,
        state["update"],
        source.parent.name,
    )


def validate(source, seconds):
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "student.pt"
        package(source, path)
        sim = StudentPlayback(path, reset_mode="default").player
        rows = [_kicking_episode(sim, base, row, duration_s=seconds) for base, row in cases()]
    # Lexicographic tie-breaks apply only when the primary scores match.
    means = {
        k: float(np.mean([r[k] for r in rows]))
        for k in ("success", "progress", "post_touch_progress_m", "reached_ball", "fall", "steps")
    }
    score = [
        10 * means["success"] + 5 * means["progress"],
        means["post_touch_progress_m"],
        means["reached_ball"],
        -means["fall"],
        means["steps"],
    ]
    return dict(
        run=source.parent.name,
        checkpoint=source.name,
        validation_horizon_s=seconds,
        plan=cases(),
        means=means,
        rank=score,
        episodes=rows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("updates", nargs="+", type=int)
    p.add_argument("--seconds", type=int, default=60)
    args = p.parse_args()
    torch.set_num_threads(2)
    directory = args.directory
    sources = [directory / f"u{j:04d}.pt" for j in args.updates]
    for src in sources:
        path = src.with_suffix(f".valid{args.seconds}.json")
        if path.exists() and path.stat().st_mtime > src.stat().st_mtime:
            result = json.loads(path.read_text())
            assert result["checkpoint"] == src.name and result["plan"] == json.loads(
                json.dumps(cases())
            )
        else:
            result = validate(src, args.seconds)
            path.write_text(json.dumps(result, indent=2) + "\n")
        print(src, result["means"], flush=True)


if __name__ == "__main__":
    main()

"""Independent, stratified selection for the goal-line refinement; no public inputs."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from course_evaluation.runner import _kicking_episode
from q1_soccer.play import StudentPlayback

from .freeze import mask_ball
from .validate import package

GRID = (30, 60, 90, 120, 150)


def plan(finish=False):
    rng = np.random.default_rng(428187 if finish else 367172)
    starts = (
        ((-1.08, 0.03), (1.10, 0.83), (-0.94, -0.08), (0.94, 1.07))
        if finish
        else ((-1.18, -0.16), (0.78, 0.91), (-0.82, 0.21), (1.19, -0.76))
    )
    rows = []
    for ball in starts:
        for dist in (0.4, 0.8, 1.5, 3.0):
            for heading in (-60.0, 0.0, 60.0):
                i = len(rows)
                angle = rng.uniform(0, 2 * np.pi)
                offset = 0.05 * np.sqrt(rng.random()) * np.array([np.cos(angle), np.sin(angle)])
                case = dict(distance=dist, heading_degrees=heading, ball_xy=list(ball))
                row = dict(
                    case_id=f"holdout-{i + 1:02d}",
                    seed=(927400 if finish else 817300) + i,
                    position_offset_xy_m=offset.tolist(),
                    yaw_offset_deg=float(rng.uniform(-5, 5)),
                )
                rows.append((case, row))
    return rows


def metrics(rows):
    win = sum(r["success"] for r in rows)
    gain = np.mean([r["progress"] for r in rows]).item()
    falls = sum(r["fall"] for r in rows)
    times = [r["completion_time_s"] for r in rows if r["success"]]
    mean_time = float(np.mean(times)) if times else None
    return dict(
        verified=win,
        total=len(rows),
        mean_progress=gain,
        falls=falls,
        mean_time_s=mean_time,
        score=10 * win / len(rows) + 5 * gain,
    )


def evaluate(src, directory, finish=False):
    tag = src.parent.name + "-" + src.stem
    dest = directory / (tag + ".json")
    log = directory / (tag + ".jsonl")
    directory.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        raise FileExistsError(dest)
    rows = []
    trials = plan(finish)
    if log.exists():
        if log.stat().st_mtime < src.stat().st_mtime:
            raise ValueError("The candidate changed")
        rows = [json.loads(line) for line in log.read_text().splitlines()]
        assert [r["seed"] for r in rows] == [case[1]["seed"] for case in trials[: len(rows)]]
    with tempfile.TemporaryDirectory() as tmp, log.open("a") as stream:
        weights = Path(tmp) / "student.pt"
        package(src, weights)
        player = StudentPlayback(weights, reset_mode="default").player
        for case, params in trials[len(rows) :]:
            r = _kicking_episode(player, case, params, duration_s=60.0)
            rows.append(r)
            print(json.dumps(r), file=stream, flush=True)
            if len(rows) % 12 == 0:
                print(tag, metrics(rows), flush=True)
    assert len(rows) == len(trials)
    dest.write_text(
        json.dumps(dict(candidate=tag, metrics=metrics(rows), episodes=rows), indent=2) + "\n"
    )


def select(root, line, folder, finish=False):
    if finish:
        paths = [root / "aim" / "u0120.pt", root / "line" / "u0120.pt"] + [
            line / f"u{j:04d}.pt" for j in (40, 80, 120)
        ]
    else:
        paths = [root / "aim" / "u0120.pt"] + [line / f"u{j:04d}.pt" for j in GRID]
    reports = []
    for src in paths:
        tag = src.parent.name + "-" + src.stem
        report = folder / (tag + ".json")
        d = json.loads(report.read_text())
        assert d["candidate"] == tag and report.stat().st_mtime >= src.stat().st_mtime
        assert [r["seed"] for r in d["episodes"]] == [row["seed"] for _, row in plan(finish)]
        assert metrics(d["episodes"]) == d["metrics"]
        reports.append(dict(candidate=tag, **d["metrics"]))

    def rank(i):
        d = reports[i]
        return (d["score"], -d["falls"], -(d["mean_time_s"] or 60))

    k = max(range(len(paths)), key=rank)
    summary = dict(incumbent=reports[0], winner=reports[k], candidates=reports)
    print(json.dumps(summary, indent=2))
    out = folder / "frozen"
    out.mkdir(exist_ok=False)
    (out / "selection.json").write_text(json.dumps(summary, indent=2) + "\n")
    package(paths[k], out / "kicking.pt")
    mask_ball(out / "kicking.pt", out / "no_ball.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument(
        "--finish", action="store_true", help="Use the separate finishing validation bank."
    )
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--evaluate", type=Path, nargs="+")
    group.add_argument("--select", nargs=2, type=Path, metavar=("PRIOR_RUNS", "LINE_RUN"))
    args = ap.parse_args()
    torch.set_num_threads(2)
    if args.evaluate:
        for src in args.evaluate:
            evaluate(src, args.folder, args.finish)
    else:
        select(*args.select, args.folder, args.finish)

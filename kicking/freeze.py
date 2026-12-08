"""Freeze the validation winner, its inference ablation and an independently trained comparator."""

import argparse
import json
from pathlib import Path

import torch

from .policy import LAG
from .validate import cases, package

GRID = {"base": (120, 180, 240, 300), "drive": (120, 180, 240, 300), "aim": (60, 120)}


def mask_ball(source, target):
    bundle = torch.load(source, weights_only=True, map_location="cpu")
    start = 79 + len(LAG)
    bundle["actor"]["decoder.0.weight"][:, start : start + 3] = 0
    bundle["training"] += "/no_ball"
    torch.save(bundle, target)


def freeze(root, dst):
    runs = []
    for name, updates in GRID.items():
        for j in updates:
            src = root / name / f"u{j:04d}.pt"
            record = src.with_suffix(".valid60.json")
            r = json.loads(record.read_text())
            assert r["run"] == name and r["checkpoint"] == src.name
            assert r["plan"] == json.loads(json.dumps(cases()))
            assert len(r["episodes"]) == 12 and r["validation_horizon_s"] == 60
            assert record.stat().st_mtime >= src.stat().st_mtime
            runs.append({k: r[k] for k in ("run", "checkpoint", "means", "rank")})
    winner = max(runs, key=lambda r: r["rank"])
    # Use the other independently trained run, never a second point on the same trajectory.
    other = "drive" if winner["run"] == "base" else "base"
    baseline = max((r for r in runs if r["run"] == other), key=lambda r: r["rank"])
    dst.mkdir(parents=True, exist_ok=False)
    for candidate, filename in [(winner, "kicking.pt"), (baseline, "baseline.pt")]:
        package(root / candidate["run"] / candidate["checkpoint"], dst / filename)
    mask_ball(dst / "kicking.pt", dst / "no_ball.pt")
    selection = dict(winner=winner, baseline=baseline, candidates=runs)
    (dst / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(json.dumps(dict(winner=winner, baseline=baseline), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--mask-only",
        action="store_true",
        help="Derive an ablation file directly from a frozen actor.",
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mask_only:
        if args.destination.exists():
            raise FileExistsError(args.destination)
        mask_ball(args.source, args.destination)
    else:
        freeze(args.source, args.destination)

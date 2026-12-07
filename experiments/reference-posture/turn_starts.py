"""Paired left-turn development starts with the course's measured contact phases."""
import argparse
from pathlib import Path

import numpy as np
import torch

from refine import NaturalActor
from screen import OUT, PARENT_SHA, atomic_json, bundle, digest
from start_offset import OffsetEnvironment, draw_offsets
from pole_task.source_runtime import run_source_episode


def paired_turns(actor, actor_data, directory, name, first_seed, count):
    robot, motions, cases, _ = actor_data
    case = cases[name]
    clip = next(i for i, c in enumerate(motions.cases) if c.identity == case.identity)
    results = []
    for seed in range(first_seed, first_seed + count):
        xy, yaw = draw_offsets(np.random.default_rng(seed), 1)
        xml = directory / f"{name}.xml"
        env = OffsetEnvironment(case, xml, robot, seed=seed, offset_xy=xy[0], yaw_deg=yaw[0])
        ep = run_source_episode(actor, robot, motions, case, clip, xml, environment=env,
                                start_frame=0, seed=seed)
        row = ep.result
        results.append(dict(seed=seed, xy=xy[0].tolist(), yaw=float(yaw[0]), steps=row["steps"],
                            completed=row["route_success"], slip=row["foot_slip_mean_m_s"],
                            fraction=row["foot_slip_fraction"], phases=row["foot_slip_phases"],
                            fall=row['fall'], collision=row['pole_collision'], endpoint_m=row['endpoint_distance_m'],
                            route_xy_rmse_m=row['root_xy_rmse_m']))
    assert len(results) == count and all(r["steps"] > 0 for r in results)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("head", type=Path)
    parser.add_argument("--first-seed", type=int, default=681501)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--case", choices=("left_turn","right_turn"), default="left_turn")
    parser.add_argument("--exported",action="store_true",help="Use the deployment policy with its episode reset")
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("count must be positive")
    torch.set_num_threads(1)
    path = args.head.resolve()
    prefix = "turn-starts" if args.case=="left_turn" else "right-turn-starts"
    directory = path.parent / f"{prefix}-{path.stem}-{args.first_seed}-{args.count}"
    directory.mkdir(exist_ok=True)
    actor_data = bundle(directory)
    if args.exported:
        actor=torch.jit.load(str(path),map_location='cpu').eval()
    else:
        actor = NaturalActor(actor_data, True).eval()
        blob = torch.load(path, weights_only=True)
        assert blob["parent"] == PARENT_SHA
        actor.load_head(blob)
    results=paired_turns(actor,actor_data,directory,args.case,args.first_seed,args.count)
    atomic_json(directory / "paired.json", dict(head_sha256=digest(path), rows=results))
    print(directory.name, sum(r["completed"] for r in results), "/", args.count, flush=True)


if __name__ == "__main__":
    main()

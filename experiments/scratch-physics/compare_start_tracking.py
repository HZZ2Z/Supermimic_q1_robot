"""Paired comparison on fresh development starts after both policies are selected."""
import argparse
import json
from pathlib import Path

from pole_task.inference import load_pole_actor
from pole_task.source_playback import load_course_bundle
from pole_task.source_training import atomic_json
from start_offset import evaluate_starts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("control", type=Path)
    parser.add_argument("stronger_tracking", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = args.output.parent
    directory.mkdir(parents=True, exist_ok=True)
    robot, motions, cases, _ = load_course_bundle(
        args.parent.parent/"config.json", directory/"references", cache_dir=directory/"cache")
    report = {}
    for label, path in (("parent", args.parent), ("A", args.control), ("B", args.stronger_tracking)):
        actor, identity = load_pole_actor(path, "cpu")
        starts = evaluate_starts(actor, robot, motions, cases["nominal-01"],
                                 directory/"evaluation.xml", seeds=range(83101, 83117))
        report[label] = dict(path=str(path.resolve()), sha256=identity["checkpoint_sha256"],
                             completed=sum(r["route_success"] for r in starts), starts=starts)
        print(f"{label}: {report[label]['completed']}/16 completed", flush=True)
    pairs = zip(report["A"]["starts"], report["B"]["starts"], strict=True)
    labels = {(True, True): "both", (True, False): "only_A",
              (False, True): "only_B", (False, False): "neither"}
    outcomes = dict.fromkeys(labels.values(), 0)
    for control, stronger in pairs:
        assert control["seed"] == stronger["seed"] and control["offset_xy"] == stronger["offset_xy"]
        outcome = labels[control["route_success"], stronger["route_success"]]
        outcomes[outcome] += 1
    report["paired_outcomes"] = outcomes
    atomic_json(args.output, report)
    print(json.dumps(outcomes))


if __name__ == "__main__":
    main()

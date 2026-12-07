"""Final five-case gait measurements and course v3 scores for locked policies."""
import argparse
import json
import shutil
from pathlib import Path

import torch
from course_evaluation.runner import main as course_evaluation
from pole_task import COURSE_ROOT
from pole_task.inference import load_pole_actor
from pole_task.source_playback import load_course_bundle
from pole_task.source_runtime import evaluate_source_cases
from pole_task.source_training import atomic_json, evaluation_cases_for, source_acceptance
from gait import gait_metrics


def render_nominal(output, scene, heading_reference, tracks):
    import imageio.v2 as imageio
    import mujoco
    import numpy as np
    from PIL import Image, ImageDraw

    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 115, -12, 1.8
    partial = output.with_suffix(".partial.mp4")
    with mujoco.Renderer(model, height=288, width=360) as renderer, imageio.get_writer(
        str(partial), fps=25, codec="libx264", macro_block_size=2, quality=8
    ) as writer:
        for frame in range(0, min(map(len, tracks.values())), 2):
            panel = Image.new("RGB", (360 * len(tracks), 320), "#17232c")
            draw = ImageDraw.Draw(panel)
            cam.lookat[:] = [*heading_reference[frame, :2], .35]
            for col, (label, poses) in enumerate(tracks.items()):
                data.qpos[:] = poses[frame]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=cam)
                panel.paste(Image.fromarray(renderer.render()), (360 * col, 32))
                draw.text((360 * col + 8, 8), f"{label}   {frame*.02:.2f} s", fill="white")
            writer.append_data(np.asarray(panel))
    partial.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("d0", type=Path)
    parser.add_argument("d1", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-selected", action="store_true", help="Reuse unchanged baseline scores and render improved candidates")
    parser.add_argument("--labels", nargs=3, default=["B900", "D0", "D1"], choices=["B900", "D0", "D1", "D1-125", "H0", "H1"])
    args = parser.parse_args()
    if len(set(args.labels)) != 3:
        parser.error("Expected three distinct policy labels")
    torch.set_num_threads(1)
    out = args.output.parent
    out.mkdir(parents=True, exist_ok=True)
    robot, motions, cases, config = load_course_bundle(
        COURSE_ROOT/"pole_task/config.json", out/"references", cache_dir=out/"cache")
    ordered = evaluation_cases_for(config, list(cases.values()))
    results = {}
    tracks = {}
    baseline = args.labels[0]
    for label, path in zip(args.labels, (args.parent, args.d0, args.d1), strict=True):
        actor, identity = load_pole_actor(path, "cpu")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        update = checkpoint["update"]
        if label == baseline:
            parent_state = checkpoint["actor"]
        elif args.review_selected and update == 0:
            state = checkpoint["actor"]
            if state.keys() != parent_state.keys() or not all(torch.equal(v, parent_state[k]) for k,v in state.items()):
                raise ValueError("Update zero differs from the parent baseline")
            results[label] = dict(results[baseline], checkpoint_sha256=identity["checkpoint_sha256"],
                                  selected_update=0, evaluation_reused_from=baseline)
            print(label, "selected update 0: identical parent actor; using its evaluation", flush=True)
            continue

        def measure(episode, robot):
            if args.review_selected and episode.case.case_id == "nominal-01":
                tracks[f"{label} (update {update})"] = episode.states[:, :29].copy()
                shutil.copyfile(out/"five.xml", out/"nominal.xml")
            return gait_metrics(episode, robot)

        cases_result = evaluate_source_cases(actor, robot, motions, ordered, out/"five.xml",
                                             seed=20261103, config=config, episode_metrics=measure)
        accepted = source_acceptance(cases_result, config) and all(
            r["route_success"] for r in cases_result.values())
        course_path = out/label/"course.json"
        course_evaluation(["--task", "pole-weaving", "--device", "cpu", "--episodes", "40",
                           "--checkpoint", str(path), "--output", str(course_path)])
        course = json.loads(course_path.read_text())
        results[label] = {"checkpoint_sha256": identity["checkpoint_sha256"],
                          "selected_update": checkpoint["update"], "passed_five": accepted,
                          "cases": cases_result, "course_successes": course["overall"]["successes"],
                          "course_score": course["task_score_out_of_15"]}
        print(label, "update", checkpoint["update"], "five-case pass", accepted,
              "nominal roll (deg)", cases_result["nominal-01"]["gait"],
              "course", results[label]["course_successes"], "/40", flush=True)
    atomic_json(args.output, results)
    if args.review_selected and len(tracks) > 1:
        render_nominal(out/"nominal-replay.mp4", out/"nominal.xml", cases["nominal-01"].qpos, tracks)
        print("Replay:", out/"nominal-replay.mp4", flush=True)


if __name__ == "__main__":
    main()

"""Reproduce and render the archived PPO-05 fall with the official start."""
import argparse
from functools import partial
import json
from pathlib import Path

import imageio_ffmpeg
import mujoco
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import torch

from course_evaluation.custom_policy import load_custom_policy
from course_evaluation.protocol import evaluation_plan
from pole_task import data as course_data
from pole_task.source_playback import load_course_bundle
from pole_task.source_runtime import run_source_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("baseline_report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    seed = 20261104
    plan = next(row for row in evaluation_plan(task="pole-weaving", episodes=40) if row["seed"] == seed)
    original = json.loads(args.baseline_report.read_text())
    expected = next(row for row in original["episodes"] if row["seed"] == seed)
    policy = load_custom_policy("course_policy:load", args.checkpoint, "cpu")
    assert policy.identity["checkpoint_sha256"] == original["checkpoint"]["checkpoint_sha256"]
    assert policy.identity["policy_source_sha256"] == original["checkpoint"]["policy_source_sha256"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scratch = args.output.parent / "failure-references"
    course_data.Q1Motions = partial(course_data.Q1Motions, cache_dir=scratch / "cache")
    robot, motions, cases, _ = load_course_bundle(
        Path("courses/pole-weaving/pole_task/config.json"), scratch,
        device="cpu", include_grading_cases=False,
    )
    case = cases["nominal-01"]
    clip = next(i for i, motion in enumerate(motions.cases) if motion.identity == case.identity)
    scene = scratch / "course-evaluation.xml"
    policy.reset(seed)

    def actor(history, goal):
        observation = {"history": history[0].numpy().copy(), "goal": goal[0].numpy().copy()}
        return torch.from_numpy(policy.act(observation)).unsqueeze(0)

    episode = run_source_episode(
        actor, robot, motions, case, clip, scene, start_frame=0, seed=seed, device="cpu",
        observation_noise=False, action_noise=0.0,
        initial_position_offset_xy_m=tuple(plan["position_offset_xy_m"]),
        initial_yaw_offset_deg=plan["yaw_offset_deg"],
    )
    assert expected["fall"] and episode.result["fall"]
    for key in ("steps", "success", "pole_collision", "poles_correctly_passed", "progress"):
        assert episode.result[key] == expected[key], key
    for key in ("endpoint_distance_m", "root_xy_rmse_m"):
        np.testing.assert_allclose(episode.result[key], expected[key], rtol=1e-4, atol=1e-5, err_msg=key)
    model = mujoco.MjModel.from_xml_path(str(scene))
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance, camera.azimuth, camera.elevation = 2.45, 136, -22
    font = ImageFont.truetype("DejaVuSans.ttf", 25)
    width, height = 1280, 720
    writer = imageio_ffmpeg.write_frames(
        str(args.output), (width, height), fps=50, codec="libx264",
        output_params=["-crf", "20", "-movflags", "+faststart"],
    )
    writer.send(None)
    try:
        with mujoco.Renderer(model, height=height - 104, width=width) as renderer:
            for index, state in enumerate(episode.states):
                data.qpos[:] = state[:model.nq]
                mujoco.mj_forward(model, data)
                camera.lookat[:] = [data.qpos[0] + 0.2, data.qpos[1], 0.30]
                renderer.update_scene(data, camera=camera)
                image = Image.new("RGB", (width, height), "#152731")
                image.paste(Image.fromarray(renderer.render()), (0, 58))
                overlay = ImageDraw.Draw(image)
                overlay.text((24, 14), "Pole Weaving  |  nominal-01  |  seed 20261104", font=font, fill="white")
                overlay.text((24, height - 36), f"PPO-05 baseline  |  1.0x  |  {index / 50:.2f} s",
                             font=font, fill="#e5eef2")
                if index == episode.steps:
                    overlay.text((935, height - 36), "Fall  |  Episode ended", font=font, fill="#ffc79a")
                writer.send(np.asarray(image))
    finally:
        writer.close()
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(args.output))
    assert frames == episode.steps + 1 and abs(seconds - frames / 50) < 0.02
    args.output.with_suffix(".json").write_text(json.dumps(
        {"seed": seed, "case": case.case_id, "policy": policy.identity["checkpoint_sha256"],
         "frames": frames, "seconds": seconds, "fall": True, "steps": episode.steps,
         "initial_conditions": expected["initial_conditions"]}, indent=2) + "\n")
    print(f"Matched archived fall: {episode.steps} control steps, {frames} frames, {seconds:.2f} seconds.")


if __name__ == "__main__":
    main()

"""Re-simulate labelled, uncut public episodes and render a silent team-video segment."""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import mujoco
import numpy as np
import torch
from course_evaluation.runner import _checkpoint_identity, _kicking_episode
from PIL import Image, ImageDraw, ImageFont
from q1_soccer.play import StudentPlayback

W, H, FPS = 1280, 720, 25
NAVY = "#0a1c27"
WHITE = "#f5f8f5"
DIM = "#adbec6"
LIME = "#c5f567"
ORANGE = "#ffb878"


@lru_cache(None)
def font(size, weight):
    face = {"reg": "Sans", "bold": "Sans-Bold", "mono": "SansMono"}[weight]
    return ImageFont.truetype("DejaVu" + face + ".ttf", size)


def label(d, xy, txt, size, color=WHITE, weight="reg", anchor="lm"):
    d.text(xy, str(txt), font=font(size, weight), anchor=anchor, fill=color)


def replay(player, row):
    """Capture positions only. All outcomes come from the unmodified runner."""
    snapshots = []
    original = player.step

    def record(*args, **kw):
        if not snapshots:
            snapshots.append(player.data.qpos.copy())
        reason = original(*args, **kw)
        if reason is None:
            snapshots.append(player.data.qpos.copy())
        return reason

    player.step = record
    try:
        initial = row["initial_conditions"]
        plan = dict(
            seed=row["seed"],
            case_id=row["case_id"],
            **{k: initial[k] for k in ("position_offset_xy_m", "yaw_offset_deg")},
        )
        check = _kicking_episode(player, initial["base_case"], plan, duration_s=60.0)
    finally:
        player.step = original
    for key in (
        "steps",
        "terminal_cause",
        "first_touch_s",
        "verified_success",
        "progress",
        "post_touch_progress_m",
    ):
        if check[key] != row[key]:
            raise ValueError((row["seed"], key, check[key], row[key]))
    assert len(snapshots) == row["steps"] + 1
    return np.asarray(snapshots)


def scene(ren, model, data, q, angle):
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    sep = np.linalg.norm(q[:2] - q[29:31])
    cam.lookat[:] = [*(0.5 * (q[:2] + q[29:31])), 0.30]
    cam.distance = 1.74 + 0.78 * sep
    cam.azimuth = angle
    cam.elevation = -15 - min(13, 2.1 * sep)
    ren.update_scene(data, camera=cam)
    return Image.fromarray(ren.render())


def broadcast(pic, row, key, speed, n, gain):
    page = Image.new("RGB", (W, H), NAVY)
    page.paste(pic, (0, 78))
    d = ImageDraw.Draw(page)
    label(d, (35, 39), "Q1   /   KICKING", 27, LIME, "bold")
    label(d, (304, 39), f"SEED  {row['seed']}", 23, WHITE, "mono")
    label(d, (634, 39), "CKPT  " + key, 22, DIM, "mono")
    label(d, (1244, 39), f"{speed:g}×   /   UNCUT", 22, WHITE, "bold", "rm")
    p = n / row["steps"]
    d.rectangle((0, 638, W, 642), fill="#375061")
    d.rectangle((0, 638, round(W * p), 642), fill=LIME)
    label(d, (36, 681), f"{n / 500:05.2f} s", 25, WHITE, "mono")
    c = row["initial_conditions"]["base_case"]
    label(
        d, (235, 681), f"Start   {c['distance']:.1f} m   /   {c['heading_degrees']:+.0f}°", 22, DIM
    )
    touched = row["first_touch_s"] is not None and n / 500 >= row["first_touch_s"]
    phrase = f"Best gain after touch    {gain:.2f} m" if touched else "No foot contact yet"
    label(d, (1244, 681), phrase, 24, LIME if touched else WHITE, "bold", "rm")
    return page


def slate(key, tag, title, sub, detail, good=True):
    im = Image.new("RGB", (W, H), NAVY)
    d = ImageDraw.Draw(im)
    color = LIME if good else ORANGE
    label(d, (68, 70), "Q1    /    SOCCER KICKING", 24, LIME, "bold")
    label(d, (1210, 70), "CKPT  " + key, 22, DIM, "mono", "rm")
    d.line((68, 124, 1210, 124), fill="#446070", width=2)
    label(d, (68, 224), tag, 23, color, "mono")
    label(d, (64, 320), title, 54, WHITE, "bold")
    label(d, (68, 416), sub, 29, WHITE)
    label(d, (68, 596), detail, 23, DIM)
    return im


def summary(report, key):
    totals = report["overall"]
    events = totals["event_counts"]
    im = Image.new("RGB", (W, H), NAVY)
    d = ImageDraw.Draw(im)
    label(d, (68, 65), "Q1    /    SOCCER KICKING", 24, LIME, "bold")
    label(d, (1210, 65), "CKPT  " + key, 22, DIM, "mono", "rm")
    label(d, (64, 159), "All 40 evaluation episodes", 48, WHITE, "bold")
    for i, (what, val) in enumerate(
        [
            ("Verified goals", str(totals["successes"]) + "/40"),
            ("Effective kicks", str(events["effective_kick"]) + "/40"),
            ("Mean progress", f"{totals['mean_progress']:.3f}"),
            ("Task score", f"{report['task_score_out_of_15']:.2f}/15"),
        ]
    ):
        x = 68 + i * 292
        label(d, (x, 300), val, 48, LIME, "bold")
        label(d, (x, 360), what, 23, WHITE)
    d.line((68, 428, 1210, 428), fill="#446070", width=2)
    for i, (name, k) in enumerate(
        [
            ("Goals", "goal"),
            ("Falls", "fall"),
            ("Timeouts", "timeout"),
            ("Out of bounds", "out_of_bounds"),
        ]
    ):
        label(d, (68 + i * 292, 500), f"{name}   {events[k]}", 24, WHITE, "bold")
    label(
        d,
        (68, 632),
        "Public seeds 20261103–20261142    /    60 s limit    /    Course evaluator v3",
        22,
        DIM,
    )
    return im


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("results", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("clips", nargs="+", help="SEED:SPEED, e.g. 20261103:2")
    args = ap.parse_args()
    torch.set_num_threads(2)
    report = json.loads(args.results.read_text())
    digest = report["checkpoint"]["checkpoint_sha256"]
    assert digest == _checkpoint_identity(args.checkpoint)["checkpoint_sha256"]
    assert len(report["episodes"]) == 40
    key = digest[:10].upper()
    player = StudentPlayback(args.checkpoint, reset_mode="default").player
    model = player.model
    model.vis.quality.offsamples = 2
    model.vis.quality.shadowsize = 1024
    data = mujoco.MjData(model)
    writer = imageio_ffmpeg.write_frames(
        str(args.output),
        (W, H),
        fps=FPS,
        codec="libx264",
        pix_fmt_out="yuv420p",
        quality=None,
        output_params=["-crf", "17", "-preset", "fast", "-movflags", "+faststart", "-threads", "4"],
    )
    writer.send(None)
    frames = 0

    def hold(im, duration):
        nonlocal frames
        buf = im.tobytes()
        for _ in range(round(duration * FPS)):
            writer.send(buf)
            frames += 1

    timeline = []
    try:
        with mujoco.Renderer(model, height=560, width=W) as ren:
            hold(
                slate(
                    key,
                    "MUJOCO    /    LEARNED CONTROL",
                    "From approach to impact",
                    "A PPO policy controls both legs from delayed ball observations.",
                    "Selected episodes follow. The final screen covers all 40 trials.",
                ),
                5,
            )
            for clip in args.clips:
                seed, speed = clip.split(":")
                speed = float(speed)
                step = round(500 * speed / FPS)
                assert step > 0 and step * FPS == 500 * speed
                row = next(r for r in report["episodes"] if r["seed"] == int(seed))
                path = replay(player, row)
                first = row["first_touch_s"]
                gain = np.zeros(len(path))
                if first is not None:
                    k = round(500 * first)
                    dist = np.linalg.norm(path[k:, 29:31] - [7.0, 0.0], axis=1)
                    gain[k:] = np.maximum.accumulate(dist[0] - dist)
                start = frames
                print(
                    "Verified seed", seed, "steps", len(path) - 1, "start frame", start, flush=True
                )
                samples = list(range(0, len(path) - 1, step)) + [len(path) - 1]
                for n in samples:
                    pic = scene(ren, model, data, path[n], 53)
                    frame = broadcast(pic, row, key, speed, n, gain[n])
                    writer.send(frame.tobytes())
                    frames += 1
                timeline.append(
                    dict(
                        seed=int(seed),
                        speed=speed,
                        first_frame=start,
                        last_frame=frames - 1,
                        physics_steps=row["steps"],
                        end=row["terminal_cause"],
                        replay_match=True,
                    )
                )
                end = (
                    "Verified goal"
                    if row["success"]
                    else "Fall"
                    if row["fall"]
                    else "Out of bounds"
                    if row["out_of_bounds"]
                    else "Time limit"
                )
                sub = (
                    "No valid foot contact."
                    if first is None
                    else f"First contact at {first:.2f} s. Best post-contact gain: {row['post_touch_progress_m']:.2f} m."
                )
                detail = f"Progress   {row['progress']:.2f} / 1.00      •      Effective kick   {'yes' if row['effective_kick'] else 'no'}      •      Verified success   {'yes' if row['success'] else 'no'}"
                hold(
                    slate(
                        key,
                        f"SEED {seed}    /    {row['steps'] / 500:.2f} s SIMULATED",
                        end,
                        sub,
                        detail,
                        row["success"],
                    ),
                    4,
                )
            hold(summary(report, key), 8)
    finally:
        writer.close()
    args.output.with_suffix(".json").write_text(
        json.dumps(
            dict(
                checkpoint_sha256=digest,
                fps=FPS,
                frames=frames,
                duration_s=frames / FPS,
                clips=timeline,
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"{frames} frames, {frames / FPS:.2f}s")


if __name__ == "__main__":
    main()

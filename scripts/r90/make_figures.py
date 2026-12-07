"""Create the course results card and learning curves from archived measurements."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont


INK = "#132c38"
SOFT = "#486774"
ACCENT = "#176c65"


def font(size, bold=False):
    return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)


def card(report, destination):
    overall = report["overall"]
    metrics = overall["diagnostic_means"]
    events = overall["event_counts"]
    lower, upper = overall["success_rate_ci95_wilson"]
    image = Image.new("RGB", (1280, 720), "#eff4f2")
    draw = ImageDraw.Draw(image)
    draw.text((64, 55), "Q1 Pole Weaving", fill=INK, font=font(56, True))
    draw.text((67, 132), "R90  |  Official nominal-01  |  Seeds 20261103–20261142", fill=SOFT, font=font(28))
    draw.rounded_rectangle((64, 196, 1216, 640), radius=29, fill="white")
    draw.text((100, 224), f"{overall['successes']}/{overall['episodes']}", fill=ACCENT, font=font(88, True))
    draw.text((102, 331), "successful episodes", fill=SOFT, font=font(26))
    draw.text((670, 238), f"{report['task_score_out_of_15']:.1f}/15", fill=INK, font=font(65, True))
    draw.text((675, 331), "official task score", fill=SOFT, font=font(26))
    draw.line((102, 390, 1177, 390), fill="#d4e0df", width=2)
    draw.text((102, 418), f"{events['fall']} falls  ·  {events['pole_collision']} pole collisions", fill=INK, font=font(31, True))
    draw.text((102, 481), f"Root XY RMSE  {100*metrics['root_xy_rmse_m']:.2f} cm", fill=INK, font=font(28))
    draw.text((674, 481), f"Endpoint error  {100*metrics['endpoint_distance_m']:.2f} cm", fill=INK, font=font(28))
    draw.text((102, 552), f"Wilson 95% CI  {lower:.1%}–{upper:.1%}", fill=ACCENT, font=font(30, True))
    draw.text((674, 554), f"Completion  {overall['mean_successful_completion_time_s']:.1f} s · n={overall['successful_completion_time_count']}",
              fill=INK, font=font(28))
    image.save(destination)
    video = destination.with_suffix(".mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                    "-loop", "1", "-i", str(destination), "-t", "4", "-r", "50",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video)], check=True)
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(video))
    assert (frames, seconds) == (200, 4.0)


def training_plot(data, destination):
    image = Image.new("RGB", (1400, 820), "white")
    draw = ImageDraw.Draw(image)
    draw.text((50, 34), "Pole-weaving training curves", fill=INK, font=font(43, True))
    draw.text((51, 91), "Original development logs. Open circles mark selected checkpoints.", fill=SOFT, font=font(22))
    stages = ("PPO-01", "PPO-02", "PPO-03", "PPO-04", "PPO-05", "A-700", "B-900", "D1-125", "H1-100")
    colors = ["#356f90", "#8d5c71", "#007d74", "#b75524", "#6c55a3", "#936725", "#225999", "#007065", "#9549a1"]
    for index, stage in enumerate(("C4", *stages)):
        rows = [r for r in data if r["stage"] == stage]
        measure = "il_mse" if stage == "C4" else "nominal_steps"
        pts = [(int(r["update"]), float(r[measure]), r["picked"] == "True") for r in rows if r[measure]]
        xmax = max(x for x, _, _ in pts)
        ymax = max(y for _, y, _ in pts) * 1.08 if stage == "C4" else 675
        x, y = 54 + index % 5 * 272, 147 + index // 5 * 295
        w, h = 236, 168
        draw.text((x, y), stage, fill=INK, font=font(24, True))
        draw.text((x, y+30), "IL regression MSE" if stage == "C4" else "Nominal steps", fill=SOFT, font=font(16))
        top = y+65
        draw.line((x,top,x,top+h,x+w,top+h),fill="#95a9b0",width=2)
        draw.line((x,top,x+w,top),fill="#dbe6e8",width=2)
        draw.text((x,top-18), f"{ymax:.3f}" if stage=="C4" else "675", fill=SOFT, font=font(15))
        draw.text((x,top+h+7), "0", fill=SOFT, font=font(15))
        draw.text((x+w,top+h+7), f"{xmax} updates", anchor="ra", fill=SOFT, font=font(15))
        curve=[(x+w*u/xmax,top+h*(1-v/ymax)) for u,v,_ in pts]
        color = colors[index % len(colors)]
        draw.line(curve, fill=color, width=4)
        for ((cx,cy),(_,_,selected)) in zip(curve,pts):
            if selected:
                draw.ellipse((cx-7,cy-7,cx+7,cy+7),outline=color,fill="white",width=3)
    image.save(destination)


def pipeline(destination):
    image = Image.new("RGB", (1440, 510), "white")
    draw = ImageDraw.Draw(image)
    draw.text((52, 28), "R90 policy pipeline", font=font(48, True), fill=INK)

    def box(x, y, title, subtitle):
        draw.rounded_rectangle((x, y, x+300, y+111), 14, fill="#eff4f2", outline="#a4bcb9", width=2)
        draw.text((x+16,y+18),title,font=font(25, True),fill=INK)
        draw.text((x+16,y+60),subtitle,font=font(17),fill=SOFT)

    def arrow(x1, y1, x2, y2):
        draw.line((x1,y1,x2,y2), fill=ACCENT, width=4)
        dx = 12 if x2 > x1 else -12 if x2 < x1 else 0
        dy = 12 if y2 > y1 else -12 if y2 < y1 else 0
        draw.polygon(((x2,y2),(x2-dx+dy//2,y2-dy+dx//2),(x2-dx-dy//2,y2-dy-dx//2)),fill=ACCENT)

    x0,x1,x2,x3 = 52,397,742,1087
    y0,y1 = 114,290
    box(x0,y0,"Physics shooting","Public motions and MuJoCo")
    box(x1,y0,"C4 imitation","Random initialization")
    box(x2,y0,"Parallel PPO","PPO-01–05, then B-900")
    box(x3,y0,"Refine posture","D1, H1 and subsequent fits")
    box(x3,y1,"R89","Swing-clearance policy")
    box(x2,y1,"Damping calibration","3 Hz, fitted support estimate")
    box(x1,y1,"R90 TorchScript","Deterministic course policy")
    for a,b in ((x0,x1),(x1,x2),(x2,x3)):
        arrow(a+310,y0+55,b-8,y0+55)
    arrow(x3+150,y0+120,x3+150,y1-8)
    arrow(x3-8,y1+55,x2+309,y1+55)
    arrow(x2-8,y1+55,x1+309,y1+55)
    draw.text((52, 444), "The damping stage uses R89 commands and support estimates learned from student rollouts.",
              font=font(23),fill=SOFT)
    image.save(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("curves", type=Path)
    parser.add_argument("video_dir", type=Path)
    parser.add_argument("report_dir", type=Path)
    args = parser.parse_args()
    args.video_dir.mkdir(exist_ok=True, parents=True)
    args.report_dir.mkdir(exist_ok=True, parents=True)
    card(json.loads(args.report.read_text()), args.video_dir/"official-40-summary.png")
    pipeline(args.report_dir/"policy-pipeline.png")
    with args.curves.open() as stream:
        training_plot(list(csv.DictReader(stream)), args.report_dir/"learning-curves.png")


if __name__ == "__main__":
    main()

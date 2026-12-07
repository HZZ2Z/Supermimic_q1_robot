"""Preflight, continuation and calibration steps for reproduce_all.sh."""
import argparse
from hashlib import sha256
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


REPO = Path(__file__).resolve().parents[2]
GAIT_STAGES = (("gait-low-lr", "D1-125", 125), ("hip-yaw", "H1-100", 100))
ARCHIVE = REPO / "outputs/reference-posture-1205"
CALIBRATION_INPUTS = (
    "landing-reviewed-r78/policy.pt",
    "waist-response-r64/150.pt",
    "swing-clearance-r89/25-policy.pt",
)
FROZEN = REPO / "courses/pole-weaving/policies/r90/policy.pt"


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def run_gait(stage, parent, output, *, check=False):
    config = read_json(REPO / f"courses/pole-weaving/pole_task/config-{stage}.json")
    trainer = REPO / config["trainer_snapshot"]
    identity = read_json(trainer.with_name("identity.json"))
    for name, field in (("trainer.py", "code_sha256"), ("gait.py", "gait_code_sha256"),
                        ("start_offset.py", "start_offset_code_sha256")):
        if digest(trainer.with_name(name)) != identity[field]:
            raise ValueError(f"Archived source hash differs: {trainer.with_name(name)}")

    if check:
        parent = REPO / config["parent"]
    parent_hash = digest(parent)
    if check and parent_hash != config["parent_sha256"]:
        raise ValueError(f"Archived parent hash differs: {parent}")

    options = dict(config["ppo"])
    if check:
        options["device"] = "cpu"
    config.update(ppo=options, parent=str(parent), parent_sha256=parent_hash, output_root=str(output.parent))
    output.with_suffix(".recipe.json").write_text(json.dumps(config, indent=2) + "\n")
    command = [sys.executable, "-u", str(trainer), "--parent", str(parent),
               "--parent-sha256", parent_hash, "--output", str(output)]
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                command.append(flag)
        else:
            command.extend((flag, str(value)))

    print(f"{stage}: {'CPU preflight' if check else f'training from {parent}'}", flush=True)
    if check:
        result = subprocess.check_output([*command, "--check"], text=True)
        if not json.loads(result)["training_ready"]:
            raise RuntimeError(f"Preflight failed: {stage}")
        print(f"{stage}: CPU preflight passed", flush=True)
    else:
        subprocess.run(command, check=True)


def calibration_modules(directory):
    sys.path.insert(0, str(REPO / "experiments/reference-posture"))
    screen = importlib.import_module("screen")
    # These archived scripts import OUT from screen. Redirect it before importing either.
    screen.OUT = directory
    return tuple(importlib.import_module(name) for name in
                 ("ankle_calibrate", "export_ankle_selection"))


def check(directory):
    for stage, name, _ in GAIT_STAGES:
        run_gait(stage, None, directory / name, check=True)
    for module in calibration_modules(directory):
        if module.OUT != directory or not callable(module.main):
            raise RuntimeError(f"Could not preflight {module.__name__}")
        print(f"{module.__name__}.py: import and isolated output binding passed")


def gait(directory):
    parent = directory / "start-tracking-b/best.pt"
    for stage, name, update in GAIT_STAGES:
        output = directory / name
        run_gait(stage, parent, output)
        parent = output / f"checkpoint-{update:06d}.pt"
        if not parent.is_file():
            raise FileNotFoundError(f"Expected continuation checkpoint: {parent}")
    subprocess.run([sys.executable, str(REPO / "experiments/posture-calibration/q1_make_calibrated.py"),
                    str(REPO / "outputs/pose-optimization-1205"), str(parent),
                    str(directory / "Cal125"), "fixed-dev"], check=True)


def calibration(directory):
    import numpy as np
    import torch

    directory.mkdir()
    for name in CALIBRATION_INPUTS:
        target = directory / name
        target.parent.mkdir()
        shutil.copy2(ARCHIVE / name, target)

    calibrate, export = calibration_modules(directory)
    calibrate.main()
    fit = directory / "ankle-calibration-r86"
    archived_fit = ARCHIVE / "ankle-calibration-r86"
    for name in ("training.json", "selection.json"):
        if read_json(fit / name) != read_json(archived_fit / name):
            raise ValueError(f"R86 did not reproduce archived {name}")
    export.main()

    frozen = directory / "frozen-r90-development"
    frozen.mkdir()
    policy = torch.jit.load(str(FROZEN), map_location="cpu").eval()
    export.run_cases(policy, export.bundle(frozen), export.DEV, frozen, record=True)
    reproduced = directory / "clearance-damping-r90/eval-100"
    for case in export.DEV:
        with np.load(reproduced / f"{case}.npz") as fresh, np.load(frozen / f"{case}.npz") as prior:
            for key in ("state", "ref", "actions"):
                np.testing.assert_array_equal(fresh[key], prior[key], err_msg=f"{case}/{key}")
    print("R86 calibration records and R90 frozen-policy development traces match.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("check", "gait", "calibration"))
    parser.add_argument("directory", type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    if args.directory == REPO or REPO in args.directory.parents:
        parser.error("reproduction output must be outside the source repository")
    {"check": check, "gait": gait, "calibration": calibration}[args.step](args.directory)


if __name__ == "__main__":
    main()

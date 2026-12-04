"""Adapter for running the student's policy alongside a separately installed course evaluator."""
import atexit
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np


class CoursePolicy:
    def __init__(self, checkpoint, device):
        if str(device) != "cpu":
            raise ValueError("The locked evaluation uses CPU inference")
        here = Path(__file__).resolve()
        root = here.parents[2]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(root / name) for name in (
            "courses/pole-weaving", "shared/supermimic", "shared/q1-mujoco")))
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(here), str(Path(checkpoint).resolve())],
            cwd=root, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        atexit.register(self.close)
        if self.process.stdout.read(1) != b"+":
            self.close()
            raise RuntimeError("Student policy failed to initialize")

    def reset(self, seed):
        self.process.stdin.write(b"R" + struct.pack("<q", seed))
        self.process.stdin.flush()

    def act(self, observation):
        frames = np.asarray(observation["history"], dtype="<f4")
        goal = np.asarray(observation["goal"], dtype="<f4")
        if frames.shape != (10, 78) or goal.shape != (570,):
            raise ValueError("Expected 10x78 history and 570 goal values")
        self.process.stdin.write(b"A" + frames.tobytes() + goal.tobytes())
        self.process.stdin.flush()
        data = self.process.stdout.read(22 * 4)
        if len(data) != 22 * 4:
            raise RuntimeError("Student inference worker stopped")
        return np.frombuffer(data, dtype="<f4").copy()

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait()
        self.process.stdout.close()
        atexit.unregister(self.close)


def load(checkpoint, device="cpu"):
    return CoursePolicy(checkpoint, device)


def serve(path):
    import torch
    from pole_task.inference import load_pole_actor
    from observation_planner import load as load_planner

    stream = sys.stdin.buffer
    reply = sys.stdout.buffer
    sys.stdout = sys.stderr
    torch.set_num_threads(1)
    planner = load_planner(path) if path.suffix == ".json" else None
    student = None if planner else load_pole_actor(path, "cpu")[0]
    reply.write(b"+")
    reply.flush()
    try:
        with torch.inference_mode():
            while command := stream.read(1):
                if command == b"R":
                    seed, = struct.unpack("<q", stream.read(8))
                    torch.manual_seed(seed)
                    if planner:
                        planner.reset(seed)
                    elif hasattr(student, "reset"):
                        student.reset(seed)
                elif command == b"A":
                    values = np.frombuffer(stream.read((780 + 570) * 4), dtype="<f4").copy()
                    history, goal = values[:780].reshape(10, 78), values[780:]
                    if planner:
                        action = planner.act({"history": history, "goal": goal})
                    else:
                        action = student(torch.from_numpy(history)[None], torch.from_numpy(goal)[None])[0].numpy()
                    reply.write(np.asarray(action, dtype="<f4").reshape(22).tobytes())
                    reply.flush()
                else:
                    raise ValueError("Invalid inference command")
    finally:
        if planner:
            planner.close()


if __name__ == "__main__":
    serve(Path(sys.argv[1]))

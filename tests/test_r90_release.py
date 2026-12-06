"""The default local actor and the submitted course policy must agree after resets."""
import hashlib
import runpy
from zipfile import ZipFile

import torch

from pole_task.inference import DEFAULT_CHECKPOINT, load_pole_actor


def test_r90_release_matches_portable_policy(tmp_path):
    actor, identity = load_pole_actor(DEFAULT_CHECKPOINT)
    with ZipFile(DEFAULT_CHECKPOINT.with_name("q1_student_posture.zip")) as archive:
        for filename in ("policy.pt", "student_posture.py"):
            assert archive.read(filename) == DEFAULT_CHECKPOINT.with_name(filename).read_bytes()
        archive.extract("policy.pt", tmp_path)
        archive.extract("student_posture.py", tmp_path)
    assert hashlib.sha256((tmp_path / "policy.pt").read_bytes()).hexdigest() == identity["checkpoint_sha256"]
    load = runpy.run_path(str(tmp_path / "student_posture.py"))["load"]
    portable = load(tmp_path / "policy.pt", device="cpu")
    history = torch.zeros(1, 10, 78)
    goal = torch.zeros(1, 570)
    with torch.no_grad():
        for seed in (1, 2):
            actor.reset(seed)
            portable.reset(seed)
            for _ in range(3):
                action = portable.act({"history": history[0].numpy(), "goal": goal[0].numpy()})
                torch.testing.assert_close(actor(history, goal)[0], torch.from_numpy(action), rtol=0, atol=0)

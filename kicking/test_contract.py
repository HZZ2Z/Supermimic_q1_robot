"""Interface tests with synthetic inputs and no reference data."""

import numpy as np
import torch
from course_evaluation.protocol import evaluation_plan
from q1_soccer.play import StudentPlayback

from .placement import plan
from .policy import SCALE, actor, export, features
from .sim import Field
from .validate import cases


def test_separation():
    v = cases()
    seeds = {r["seed"] for _, r in v}
    assert len(v) == len(seeds) == 12
    assert seeds.isdisjoint(r["seed"] for r in evaluation_plan(task="kicking"))


def test_placement_suite():
    samples = plan()
    seeds = {r["seed"] for _, r in samples}
    assert len(samples) == len(seeds) == 48
    assert seeds.isdisjoint(r["seed"] for r in evaluation_plan(task="kicking"))
    assert seeds.isdisjoint(r["seed"] for _, r in cases())
    finish_seeds = {r["seed"] for _, r in plan(True)}
    assert len(finish_seeds) == 48
    assert finish_seeds.isdisjoint(seeds)
    assert finish_seeds.isdisjoint(r["seed"] for r in evaluation_plan(task="kicking"))
    for _, row in samples + plan(True):
        assert np.linalg.norm(row["position_offset_xy_m"]) <= 0.05
        assert abs(row["yaw_offset_deg"]) <= 5


def test_student_runtime(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(532)
    f = Field(2, 104, 1)
    net = actor().eval()
    for param in net.parameters():
        with torch.no_grad():
            param.mul_(1.4)
    dest = tmp_path / "test.pt"
    export(net, f.ref.cfg, dest, 0, "test")
    runtime = StudentPlayback(dest, reset_mode="default").player
    history = torch.randn(7, 50, 79)
    result = runtime.policy(history[:, 0], history)
    expected = net(features(history[:, 0], history[:, 4], history[:, :16, 6:9].mean(1)))
    torch.testing.assert_close(
        result[:, :12], expected * torch.from_numpy(SCALE), atol=2e-6, rtol=2e-5
    )
    assert torch.count_nonzero(result[:, 12:]) == 0
    assert f.model.opt.timestep == 0.002 and f.ref.decimation == 10
    # Same neutral initialization and bounded actuator equations as the scalar runtime.
    import mujoco

    d = runtime.data
    d.qpos[:] = f.q[0]
    d.qvel[:] = f.v[0]
    mujoco.mj_forward(runtime.model, d)
    f.delay[:] = 19
    runtime.ball_delay = 19
    x, _ = f.observe()
    a = torch.tensor(runtime.observation()[None])
    torch.testing.assert_close(x[:1], features(a, a, a[:, 6:9]), atol=2e-6, rtol=2e-5)
    with torch.no_grad():
        cmd = net(x).numpy()
    f.step(cmd, 0, 1)
    for _ in range(10):
        runtime.step(auto_reset=False)
    np.testing.assert_allclose(f.q[0], d.qpos, atol=2e-6, rtol=2e-5)


def test_crossing_reward_and_extended_horizon():
    f = Field(3, 959, 1, placement=2.0, finish=True)
    # All three are at the old training horizon. Only the first two cross
    # the goal line, and only the first is actually inside the mouth.
    f.q[:, :2] = [0, 0]
    f.q[:, 29:31] = [[7.01, 0.0], [7.01, 2.1], [2.0, 0.0]]
    f.v[:] = 0
    f.t[:] = 219
    f.got[:] = True
    f.startdist[:] = 7.0
    f.best[:] = 7.0
    f.b.forward()
    reward, done, _ = f.step(np.zeros((3, 12), dtype=np.float32), 1.0, 1.0, 1.6)
    assert done.tolist() == [True, True, False]
    assert reward[0] > 4 and reward[1] < -1

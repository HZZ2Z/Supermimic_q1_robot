"""Position and world-yaw offsets at reset, with course references kept fixed."""
import mujoco
import numpy as np

from pole_task.source_environment import SourcePoleEnvironment
from pole_task.source_runtime import run_source_episode


def draw_offsets(rng, count, scale=1.):
    angle = rng.uniform(0., 2*np.pi, count)
    radius = .05 * scale * np.sqrt(rng.random(count))
    xy = radius[:, None] * np.column_stack((np.cos(angle), np.sin(angle)))
    yaw = rng.uniform(-5., 5., count) * scale
    return xy, yaw


def offset_pose(qpos, xy, yaw_deg):
    qpos[..., :2] += xy
    half = np.deg2rad(yaw_deg) / 2
    c, s = np.cos(half), np.sin(half)
    w, x, y, z = np.moveaxis(qpos[..., 3:7], -1, 0).copy()
    qpos[..., 3:7] = np.stack((c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w), axis=-1)


class OffsetEnvironment(SourcePoleEnvironment):
    def __init__(self, *args, offset_xy, yaw_deg, **kwargs):
        super().__init__(*args, **kwargs)
        self.offset_xy = offset_xy
        self.yaw_deg = yaw_deg

    def reset(self, frame=0):
        super().reset(frame)
        offset_pose(self.data.qpos, self.offset_xy, self.yaw_deg)
        mujoco.mj_forward(self.model, self.data)
        return self.state()


def evaluate_starts(actor, robot, motions, case, path, *, seeds=range(72401, 72409)):
    results = []
    clip = next(i for i, c in enumerate(motions.cases) if c.identity == case.identity)
    for seed in seeds:
        xy, yaw = draw_offsets(np.random.default_rng(seed), 1)
        env = OffsetEnvironment(case, path, robot, seed=seed, offset_xy=xy[0], yaw_deg=yaw[0])
        episode = run_source_episode(actor, robot, motions, case, clip, path,
                                     start_frame=0, seed=seed, environment=env)
        r = episode.result
        results.append(dict(seed=seed, offset_xy=xy[0].tolist(), yaw_deg=float(yaw[0]),
                            route_success=r["route_success"], steps=r["steps"],
                            root_xy_rmse_m=r["root_xy_rmse_m"], fall=r["fall"]))
    return results

"""Native double-precision batched training. No checkpoints, demonstration resets or recordings."""

import numpy as np
import torch
from expert.control import BoundedSoccerPlayer
from mujoco.batch import Batch

from .policy import SCALE, features


def local(xy, cs, sn):
    return np.stack((xy[:, 0] * cs + xy[:, 1] * sn, xy[:, 1] * cs - xy[:, 0] * sn), 1)


class Field:
    def __init__(self, n, seed, threads, placement=0.0, finish=False):
        self.finish = finish
        self.placement = placement
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.ref = p = BoundedSoccerPlayer(reset_mode="default", policy=torch.nn.Identity())
        self.model = m = p.model
        self.b = Batch(m, n, nthread=threads, persistent=True)
        self.q, self.v, self.c, self.s, self.x = (
            self.b.bind(k) for k in ("qpos", "qvel", "ctrl", "sensordata", "xpos")
        )
        self.home = p.default_pos
        self.warm = self.b.bind("qacc_warmstart")
        self.feet = [m.body(k).id for k in p.cfg["asset"]["foot_names"]]
        self.limits = m.jnt_range[m.actuator_trnid[:, 0]]
        self.act = np.zeros((n, 22), np.float32)
        self.t = np.zeros(n, int)
        self.idx = np.arange(n)
        self.queue = np.zeros((n, 20, 3), np.float32)
        self.delay = np.zeros(n, int)
        self.hist = np.zeros((n, 5, 79), np.float32)
        self.vis = np.zeros((n, 16, 3), np.float32)
        self.prev = np.zeros((n, 12), np.float32)
        self.startdist = np.zeros(n)
        self.got = np.zeros(n, bool)
        self.best = np.zeros(n)
        self.reset(self.idx, 0)

    def reset(self, ids, level):
        n = len(ids)
        if not n:
            return
        u = self.rng.uniform
        self.q[ids] = self.model.qpos0
        self.v[ids] = 0
        self.c[ids] = 0
        self.warm[ids] = 0
        ball = np.column_stack((u(-1.9, 1.9, n), u(-1.7, 1.7, n)))
        if self.finish:
            short = self.rng.random(n) < 0.25
            ball[short, 0] = u(2.0, 4.2, short.sum())
        delta = [7, 0] - ball
        self.startdist[ids] = dist = np.linalg.norm(delta, axis=1)
        forward = delta / dist[:, None]
        off = u(-0.035, 0.035, n) * level
        r = u(0.24, 0.49 + 1.15 * level, n)
        far = self.rng.random(n) < 0.2 * level
        r[far] = u(1.5, 3.2, far.sum())
        yaw = np.arctan2(delta[:, 1], delta[:, 0]) + u(-1, 1, n) * (0.13 + 1.04 * level)
        if self.placement:
            # Cover large turns and short approaches, with fresh continuous jitter.
            focused = self.rng.random(n) < 0.80
            k = focused.sum()
            r[focused] = self.rng.choice([0.4, 0.8, 1.5, 3.0], k) + u(-0.065, 0.065, k)
            yaw[focused] = np.arctan2(delta[focused, 1], delta[focused, 0]) + np.deg2rad(
                self.rng.choice([-60, 0, 60], k) + u(-7, 7, k)
            )
            off[focused] *= 0.30
        self.q[ids, :2] = ball - forward * r[:, None] + forward[:, ::-1] * [-1, 1] * off[:, None]
        self.q[ids, 2] = 0.417
        self.q[ids, 3] = np.cos(0.5 * yaw)
        self.q[ids, 6] = np.sin(0.5 * yaw)
        self.q[ids, 7:29] = self.home
        self.q[ids, 29:31] = ball
        self.q[ids, 31] = 0.11
        self.b.forward()
        self.act[ids] = 0
        self.t[ids] = 0
        self.queue[ids] = 0
        self.delay[ids] = np.clip(self.rng.normal(6, 1, n).round(), 0, 19).astype(int)
        self.got[ids] = False
        self.best[ids] = 0

    def observe(self):
        s = self.s
        w, x, y, z = s[:, 3:7].T
        yaw = np.arctan2(2 * (w * z + x * y), w * w + x * x - y * y - z * z)
        co, si = np.cos(yaw), np.sin(yaw)
        ball = self.q[:, 29:32]
        rel = local(ball[:, :2] - s[:, :2], co, si)
        goal = local([7.0, 0.0] - s[:, :2], co, si)
        d = np.linalg.norm(rel, axis=1)
        # Inverse camera rotation: optical forward is the camera's local x.
        vec = ball - s[:, 13:16]
        u = s[:, 17:20]
        cam = vec - 2 * s[:, 16:17] * np.cross(u, vec) + 2 * np.cross(u, np.cross(u, vec))
        inside = (
            (cam[:, 0] > 0)
            & (abs(cam[:, 1]) < cam[:, 0] * np.tan(np.deg2rad(43.5)))
            & (abs(cam[:, 2]) < cam[:, 0] * np.tan(np.deg2rad(29)))
        )
        seen = self.rng.random(self.n) < np.where(
            inside, np.maximum(0, 2.475 - 0.225 * np.maximum(d, 7)), 0.01 * (rel[:, 0] > -2)
        )
        self.queue[:, 1:] = self.queue[:, :-1]
        update = self.t % 2 == 0
        noisy = rel + self.rng.normal(size=(self.n, 2)) * (0.149 + 0.124 * d[:, None])
        self.queue[update, 0, :2] = (noisy * seen[:, None])[update]
        self.queue[update, 0, 2] = seen[update]
        self.hist[:, 1:] = self.hist[:, :-1]
        a = self.hist[:, 0]
        a[:, 0] = 2 * (w * y - x * z)
        a[:, 1] = -2 * (w * x + y * z)
        a[:, 2] = 2 * (x * x + y * y) - 1
        a[:, 3:6] = s[:, 10:13]
        a[:, 6:9] = self.queue[self.idx, self.delay]
        a[:, 9:11] = goal
        a[:, 11] = co
        a[:, 12] = si
        a[:, 13:35] = self.q[:, 7:29] - self.home
        a[:, 35:57] = self.v[:, 6:28] * 0.1
        a[:, 57:] = self.act
        fresh = self.t == 0
        self.hist[fresh] = a[fresh, None, :]
        self.vis[:, 1:] = self.vis[:, :-1]
        self.vis[:, 0] = a[:, 6:9]
        self.vis[fresh] = a[fresh, None, 6:9]
        obs = features(
            torch.from_numpy(a),
            torch.from_numpy(self.hist[:, 4]),
            torch.from_numpy(self.vis.mean(1)),
        )
        extra = np.column_stack(
            (s[:, 7:10], rel, local(self.v[:, 28:30], co, si), self.q[:, 2], self.got)
        )
        return obs, torch.cat([obs, torch.tensor(extra, dtype=torch.float32)], dim=1)

    def step(self, cmd, level, kick, aim=0.0):
        self.prev[:] = self.act[:, :12]
        self.act[:, :12] = np.clip(cmd * SCALE, -1, 1)
        target = np.clip(self.home + self.ref.action_scale * self.act, *self.limits.T)
        q, v = self.q, self.v
        for _ in range(10):
            self.c[:] = np.clip(
                self.ref.kp * (target - q[:, 7:29]) - self.ref.kd * v[:, 6:28],
                -self.ref.effort_limits,
                self.ref.effort_limits,
            )
            self.b.step()
        self.t += 1
        ball = q[:, 29:31]
        to_goal = [7, 0] - ball
        gd = np.linalg.norm(to_goal, axis=1).clip(0.001)
        fwd = to_goal / gd[:, None]
        progress = self.startdist - gd
        dp = (progress - self.best).clip(0, 0.15)
        self.best = np.maximum(self.best, progress)
        hit = (progress > 0.012) & ~self.got
        self.got |= hit
        pos = q[:, :2]
        w, x, y, z = q[:, 3:7].T
        up = 1 - 2 * (x * x + y * y)
        gaze = (1 - 2 * (y * y + z * z)) * fwd[:, 0] + 2 * (x * y + w * z) * fwd[:, 1]
        walk = ball - pos
        dist = np.linalg.norm(walk, axis=1)
        dv = walk / np.maximum(0.1, dist)[:, None]
        approach = (dv * v[:, :2]).sum(1)
        side = walk[:, 0] * fwd[:, 1] - walk[:, 1] * fwd[:, 0]
        bvel = (v[:, 28:30] * fwd).sum(1)
        fallen = (q[:, 2] < 0.255) | (up < 0.60) | ((v[:, :6] ** 2).sum(1) > 50)
        # Dense approach value, with a post-impact switch to balancing.
        gait = np.exp(-2.8 * ((v[:, :2] - 0.78 * dv) ** 2).sum(1))
        near = np.exp(-10 * np.maximum(dist - 0.19, 0))
        motion = (
            2.5 * np.clip(approach, -0.6, 1.05)
            + 0.9 * gait
            + 0.7 * near
            - 0.24 * np.minimum(abs(side), 0.6)
        )
        reward = (
            0.43
            + 0.35 * (gaze - 1)
            - 1.8 * (1 - up)
            - 0.1 * v[:, 2] ** 2
            - 0.016 * (v[:, 3:5] ** 2).sum(1)
        )
        reward -= 0.32 * ((self.act[:, :12] - self.prev) ** 2).sum(1) + 0.055 * (
            self.act[:, :12] ** 2
        ).sum(1)
        reward += np.where(self.got, 0.72 + 0.18 * np.exp(-3 * (v[:, :2] ** 2).sum(1)), motion)
        reward += hit * 6 + kick * (dp * 29 + hit * 6 + np.clip(bvel, 0, 3) * self.got * 0.28)
        if aim:
            # Penalize sideways deflection relative to the current goal bearing.
            lateral = v[:, 28] * fwd[:, 1] - v[:, 29] * fwd[:, 0]
            line = np.exp(-np.square(lateral / (0.06 + 0.16 * np.maximum(bvel, 0))))
            reward += (
                aim
                * self.got
                * (np.clip(bvel, 0, 1.6) * line - 0.33 * np.minimum(abs(lateral), 1.0))
            )
        if self.placement:
            # Project the current trajectory onto the goal line. Discount
            # unreliable predictions for a stationary or retreating ball.
            vx, vy = v[:, 28:30].T
            miss = ball[:, 1] + (7.0 - ball[:, 0]) * vy / np.maximum(vx, 0.15)
            quality = np.exp(-0.5 * (miss / 0.82) ** 2)
            moving = self.got * np.clip(vx / 0.55, 0.0, 1.0)
            reward += self.placement * moving * (quality - 0.35)
        reward -= fallen * 12
        if self.finish:
            # A crossing is a training proxy. Only the stock evaluator verifies
            # foot contact, subsequent progress, and the one-second hold.
            crossed = ball[:, 0] > 7.0
            wide = abs(ball[:, 1]) > 4.5
            inside = crossed & (abs(ball[:, 1]) < 1.3) & self.got & ~fallen
            reward += np.where(inside, 70 + 35 * np.exp(-np.square(ball[:, 1] / 0.80)), 0.0)
            reward -= 35 * ((crossed & ~inside) | wide)
            done = fallen | (self.t >= 720) | wide | crossed
        else:
            done = fallen | (self.t >= 220) | (abs(ball[:, 1]) > 4.5) | (ball[:, 0] > 7.1)
        stats = np.stack(
            [fallen, hit, self.got, approach, gaze, up, dp, dist, done, self.t * done], 1
        )
        self.reset(np.flatnonzero(done), level)
        return reward.astype(np.float32) * 0.05, done, stats

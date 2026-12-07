"""Causal training proxy for tangential speed after a brief loss of foot load."""
import numpy as np

from pole_task.foot_contact import CONTACT_FORCE_N


class ReloadSlip:
    def __init__(self, count, dt):
        self.dt = dt
        self.max_gap = round(.020 / dt)
        self.min_age = round(.040 / dt)
        self.window = round(.010 / dt)
        self.age = np.zeros((count, 2), dtype=int)
        self.gap = np.full_like(self.age, self.max_gap + 1)
        self.remaining = np.zeros_like(self.age)
        self.touch_age = np.full_like(self.age,self.min_age)
        self.elapsed = np.zeros(count,dtype=int)
        self.previous_xy = np.zeros((count, 2, 4, 2))
        self.valid = np.zeros(count, dtype=bool)

    def reset(self, mask):
        self.age[mask] = 0
        self.gap[mask] = self.max_gap + 1
        self.remaining[mask] = 0
        self.touch_age[mask] = self.min_age
        self.elapsed[mask] = 0
        self.valid[mask] = False

    def measure(self, sensors):
        count, steps = sensors.shape[:2]
        xy = sensors[:, :, -32:-8].reshape(count, steps, 2, 4, 3)[..., :2]
        load = sensors[:, :, -8:].reshape(count, steps, 2, 4)
        total = load.sum(-1)
        loaded = total > CONTACT_FORCE_N
        delta = np.diff(xy, axis=1, prepend=self.previous_xy[:, None])
        speed = (np.linalg.norm(delta, axis=-1) * load).sum(-1) / np.maximum(total, 1.e-8) / self.dt
        speed[~self.valid, 0] = 0.
        self.previous_xy[:] = xy[:, -1]
        self.valid[:] = True
        return self.contribution(loaded,speed)

    def contribution(self, loaded, speed):
        count,steps,_=loaded.shape
        cost = np.zeros(count)
        touch_cost = np.zeros(count)
        for index in range(steps):
            stance = loaded[:, index]
            landing = stance & (self.gap > self.max_gap) & (self.elapsed[:,None] > self.max_gap)
            self.touch_age[landing] = 0
            touch_cost += (speed[:,index]*stance*(self.touch_age<self.min_age)).sum(-1)
            self.touch_age = np.minimum(self.touch_age+1,self.min_age)
            self.elapsed = np.minimum(self.elapsed+1,self.max_gap+1)
            onset = stance & (self.gap > 0) & (self.gap <= self.max_gap) & (self.age >= self.min_age)
            self.remaining[onset] = self.window
            cost += (speed[:, index] * (stance & (self.remaining > 0))).sum(-1)
            self.remaining = np.where(stance, np.maximum(0, self.remaining-1), 0)
            self.gap = np.where(stance, 0, self.gap+1)
            self.age = np.where(self.gap <= self.max_gap, self.age+1, 0)
        # Per loaded foot-time so brief events keep their actual contribution.
        count_loaded=loaded.sum((1,2)).clip(1)
        self.touchdown_speed=touch_cost/count_loaded
        return cost/count_loaded


def check():
    dt = .002
    sensors = np.zeros((1, 60, 32))
    sensors[0,:,0] = dt*np.arange(60)
    sensors[0,:,24] = 15.
    sensors[0,25:28,24] = 0.
    sensors[0,37:49,24] = 0.
    tracker = ReloadSlip(1,dt)
    np.testing.assert_allclose(tracker.measure(sensors), [5 / 45])
    np.testing.assert_allclose(tracker.touchdown_speed,[11/45])
    tracker.reset([True])
    assert tracker.measure(sensors[:,:28])[0] == 0
    np.testing.assert_allclose(tracker.measure(sensors[:,28:]), [5 / 20])
    tracker.reset([True])
    assert tracker.measure(sensors[:,28:])[0] == 0


if __name__ == "__main__":
    check()

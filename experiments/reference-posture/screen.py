"""Closed-loop reference tracking with the published causal policy inputs."""
import argparse
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/landing-response'))
from search import DEV, atomic_json, bundle, digest, load_pole_actor, metrics, run_cases, trace

OUT = ROOT / 'outputs/reference-posture-1205'
PARENT = ROOT / 'outputs/landing-response-1205/candidate.pt'
PARENT_SHA = '8d15ec42984324eaf2855b3f05f004ed4ea3afbb0def508afbea9236263a80e4'


class ReferenceTracking(torch.nn.Module):
    def __init__(self, actor, lower, upper, arm, leg, virtual=False):
        super().__init__()
        self.actor = actor
        self.lower, self.upper = lower, upper
        self.arm, self.leg = arm, leg
        self.virtual = virtual

    def reset(self, seed=None):
        self.actor.reset(seed)

    def forward(self, history, goal):
        observed = history
        if self.virtual:
            observed = history.clone()
            # The parent learned leg balance with four arm servos saturated at half a radian.
            ix = [16, 17, 20, 21]
            at_limit = observed[..., ix].abs() > .5
            observed[..., ix] = observed[..., ix].clamp(-.5, .5)
            rates = [22+i for i in ix]
            observed[..., rates] = torch.where(at_limit, 0., observed[..., rates])
        action = self.actor(observed, goal)
        target = (2 * goal[:, 7:29]).clamp(self.lower, self.upper)
        arm_idx = [16, 17, 20, 21]
        action[:, arm_idx] = torch.lerp(action[:, arm_idx], target[:, arm_idx], self.arm)
        if self.leg:
            action[:, :12] = torch.lerp(action[:, :12], target[:, :12], self.leg)
        return action


def measure(directory, case):
    with np.load(directory / f'{case}.npz') as f:
        q = f['state'][:, :29]
        ref = f['ref'][:len(q)]
    if len(q) < 64:
        return {}
    model = mj.MjModel.from_xml_path(str(directory / f'{case}.xml'))
    actual = trace(q, ref, model)
    reference = trace(ref, ref, model)
    diff = np.rad2deg(q[25:, 7:] - ref[25:, 7:])
    def rms(a):
        return float(np.sqrt(np.mean(a*a)))
    return dict(legs_deg=rms(diff[:, :12]), arms_deg=rms(diff[:, 14:]),
                elbow_deg=rms(diff[:, [17, 21]]), waist_deg=rms(diff[:, 12:14]),
                torso_deg=rms(actual[25:, 0] - reference[25:, 0]),
                head_fast_deg=metrics(actual)['highpass4_rms'][0],
                ref_head_fast_deg=metrics(reference)['highpass4_rms'][0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('arm', type=float)
    p.add_argument('leg', type=float)
    p.add_argument('--virtual', action='store_true')
    a = p.parse_args()
    assert 0 <= a.arm <= 1 and 0 <= a.leg <= 1
    assert digest(PARENT) == PARENT_SHA
    torch.set_num_threads(1)
    d = OUT / (f'arm{a.arm:g}-leg{a.leg:g}' + ('-virtual' if a.virtual else ''))
    d.mkdir(parents=True, exist_ok=True)
    data = bundle(OUT)
    scene = PARENT.parent / 'five/straight.xml'
    model = mj.MjModel.from_xml_path(str(scene))
    limits = torch.tensor(model.jnt_range[1:].T.copy(), dtype=torch.float32)
    lower, upper = 2*(limits-data[0].default_q.reshape(1,22))
    actor, _ = load_pole_actor(PARENT, 'cpu')
    policy = ReferenceTracking(actor, lower, upper, a.arm, a.leg, a.virtual)
    rows = run_cases(policy, data, DEV, d, record=True)
    report = {}
    for name, row in rows.items():
        report[name] = dict(steps=row['steps'], success=row['success'], slip=row['foot_slip_mean_m_s'],
                            **measure(d, name))
    atomic_json(d/'rows.json', rows)
    atomic_json(d/'metrics.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    main()

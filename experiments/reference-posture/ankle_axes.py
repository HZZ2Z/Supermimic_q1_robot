"""Fit the two existing ankle gains independently on four training routes."""
from itertools import product

import numpy as np
import torch

from rank import score
from refine import NaturalActor
from screen import DEV, OUT, atomic_json, bundle, digest, measure, run_cases
from search import read
from start_height import measures
from supermimic.checkpoint import atomic_save


def criteria(directory):
    fixed = score(directory)
    left = read(directory / 'rows.json')['left_turn']
    motion = read(directory / 'metrics.json')
    with np.load(directory / 'nominal-01.npz') as trace:
        height = measures(trace['state'], trace['ref'])
    values = dict(left=left['foot_slip_mean_m_s'],
                  touchdown=left['foot_slip_phases']['touchdown']['slip_mean_m_s'],
                  liftoff=left['foot_slip_phases']['liftoff']['slip_mean_m_s'])
    for case, span in zip(DEV[:2], fixed['pelvis']):
        values[f'{case}_pelvis_deg'] = span
        values[f'{case}_head_fast_deg'] = motion[case]['head_fast_deg']
    return fixed, height['worst_below_cm'], values


def main():
    torch.set_num_threads(1)
    d = OUT / 'ankle-axes-r33'
    d.mkdir(exist_ok=True)
    parent = OUT / 'support-ankle-r26/1030.pt'
    blob = torch.load(parent, weights_only=True)
    torch.testing.assert_close(blob['support_gains'], torch.tensor([1., 1., 1., 0., .3, .3]))
    data = bundle(d)
    actor = NaturalActor(data, True).eval()
    _, control_height, control = criteria(parent.parent / 'eval-1030')
    results = []
    for pitch, roll in product((0, 30, 60), repeat=2):
        index = 10000 + 100 * pitch + roll
        out = d / f'eval-{index}'
        if pitch == roll:
            out = {0: OUT/'support-hip-r25/eval-100', 30: parent.parent/'eval-1030',
                   60: parent.parent/'eval-1060'}[pitch]
        else:
            out.mkdir(exist_ok=True)
            gains = blob['support_gains'].clone()
            gains[4:] = gains.new_tensor([pitch, roll]) / 100
            checkpoint = dict(blob, support_gains=gains)
            atomic_save(checkpoint, d / f'{index}.pt')
            atomic_json(d / f'{index}-sources.json', dict(parent_sha256=digest(parent), gains=gains.tolist()))
            actor.load_head(checkpoint)
            rows = run_cases(actor, data, DEV, out, record=True)
            atomic_json(out/'rows.json', rows)
            atomic_json(out/'metrics.json', {k: measure(out, k) for k in DEV})
        fixed, height, values = criteria(out)
        ratios = [v / control[k] for k, v in values.items()]
        eligible = fixed['historical'] and fixed['form'] and height <= control_height + .03
        results.append(dict(ankle_pitch=pitch/100, ankle_roll=roll/100, directory=str(out.relative_to(OUT)),
                            eligible=eligible, worst_ratio=max(ratios), mean_ratio=float(np.mean(ratios)),
                            nominal_start_cm=height, fixed=fixed, metrics=values))
        print(pitch, roll, eligible, round(max(ratios), 3), round(np.mean(ratios), 3), flush=True)
        atomic_json(d/'grid.json', results)
    assert len(results) == 9
    best = min((r for r in results if r['eligible']), key=lambda r: (r['worst_ratio'], r['mean_ratio']))
    atomic_json(d/'selection.json', best)


if __name__ == '__main__':
    main()

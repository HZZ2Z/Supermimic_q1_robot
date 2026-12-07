"""Select nine waist coefficients using paired complete training episodes."""
import json
from pathlib import Path

import numpy as np
import torch

from motion_starts import measure_trial
from pole_task import COURSE_ROOT
from pole_task.source_playback import load_course_bundle
from refine import NaturalActor
from screen import DEV, OUT, atomic_json, digest
from start_alignment import RegisteredStart
from start_offset import draw_offsets
from supermimic.checkpoint import atomic_save


def quality(rows, baseline):
    outcomes = [(row, baseline[k]) for k, row in rows.items()]
    if any(not row['completed'] for row, _ in outcomes):
        return (1, sum(not row['completed'] for row, _ in outcomes), 0.)
    ratios = {}
    for name in DEV:
        pairs = [(r, b) for r, b in outcomes if r['case'] == name]
        ratios[name] = {
            key: np.mean([r[key] for r, _ in pairs]) / np.mean([b[key] for _, b in pairs])
            for key in ('head_fast_deg', 'slip_m_s', 'touchdown_m_s')
        }
    # Rank the worst excess across routes. Five percent head improvement is a training target.
    excess = max(max(v['head_fast_deg']/.95, v['slip_m_s'], v['touchdown_m_s']) for v in ratios.values())
    return (0, float(excess), float(np.mean([v['head_fast_deg'] for v in ratios.values()])))


def main():
    torch.set_num_threads(1)
    d = OUT/'waist-closed-loop-r70'
    d.mkdir(exist_ok=True)
    config = json.loads((COURSE_ROOT/'pole_task/config-scratch-b.json').read_text())
    config['evaluation_case_ids'] = []
    atomic_json(d/'train-config.json', config)
    data = load_course_bundle(d/'train-config.json', d/'refs', cache_dir=d/'cache')
    robot, motions, cases, _ = data
    assert set(cases) == set(DEV)
    paths = [OUT/s for s in ('waist-response-r64/150.pt', 'waist-contact-r68-protected/100.pt',
                             'waist-contact-r68-control/100.pt')]
    blobs = [torch.load(p, weights_only=True) for p in paths]
    weights = [b['waist_response_weights']*b['waist_response_gain'] for b in blobs]
    directions = [(0,0), (1,0), (0,1), (.75,0), (1.25,0), (1.5,0), (1,.25), (1.25,-.25), (.75,.25)]
    seeds = list(range(862101,862109))
    source = dict(sha256=[digest(p) for p in paths], seeds=seeds, directions=list(map(list,directions)),
                  script=digest(Path(__file__)), metrics=digest(Path(__file__).with_name('motion_starts.py')))
    path = d/'training.json'
    saved = json.loads(path.read_text()) if path.exists() else dict(source=source, trials={})
    assert saved['source'] == source
    base = NaturalActor(data, True).eval()
    trials = saved['trials']

    def state(i):
        a,b = directions[i]
        w = weights[0]+a*(weights[1]-weights[0])+b*(weights[2]-weights[0])
        return dict(blobs[0], waist_response_weights=w, waist_response_gain=1.)

    def evaluate(i, starts):
        base.load_head(state(i))
        actor = RegisteredStart(base,50,1.).eval()
        rows = trials.setdefault(str(i), {})
        for seed in starts:
            xy,yaw = draw_offsets(np.random.default_rng(seed),1)
            for name in DEV:
                key = f'{name}-{seed}'
                if key in rows:
                    assert rows[key]['xy']==xy[0].tolist() and rows[key]['yaw']==float(yaw[0])
                    continue
                case = cases[name]
                clip = next(j for j,c in enumerate(motions.cases) if c.identity==case.identity)
                row = measure_trial(actor,robot,motions,case,clip,d,name,seed,xy[0],yaw[0],True)
                rows[key] = dict(case=name,**row)
                atomic_json(path,saved)
        print('waist mixture',i,len(rows),'episodes',flush=True)

    for i in range(len(directions)):
        evaluate(i,seeds[:3])
    def first_stage(i):
        rows = {k:r for k,r in trials[str(i)].items() if r['seed'] in seeds[:3]}
        return quality(rows,trials['0'])
    finalists = [0,*sorted(range(1,len(directions)),key=first_stage)[:3]]
    for i in finalists:
        evaluate(i,seeds)
    assert all(len(trials[str(i)])==len(DEV)*len(seeds) for i in finalists)
    ranks = {i:quality(trials[str(i)],trials['0']) for i in finalists}
    winner = min(finalists,key=ranks.get)
    summary = dict(winner=winner, coefficients=directions[winner], ranks=ranks,
                   train_sha256=digest(path), source=source)
    atomic_json(d/'selection.json',summary)
    if winner:
        atomic_save(state(winner),d/'100.pt')
        atomic_json(d/'100-sources.json',dict(selection_sha256=digest(d/'selection.json'),**source))
    print(summary['winner'],ranks,flush=True)


if __name__ == '__main__':
    main()

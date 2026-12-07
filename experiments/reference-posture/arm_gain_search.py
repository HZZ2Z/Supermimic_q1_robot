"""Choose the smallest useful arm response from paired complete training runs."""
import json
from pathlib import Path

import numpy as np
import torch

from motion_starts import measure_trial
from screen import DEV,OUT,atomic_json,bundle,digest
from start_offset import draw_offsets


def quality(rows,base):
    assert rows and all(b['completed'] for b in base)
    failed=sum(not r['completed'] for r in rows)
    if failed:return (2,float(failed),0.)
    assert [(r['seed'],r['case']) for r in rows]==[(b['seed'],b['case']) for b in base]
    improvements=[];excess=[]
    for name in DEV:
        pairs=[(r,b) for r,b in zip(rows,base) if r['case']==name]
        def difference(key):
            return np.mean([r[key]-b[key] for r,b in pairs])
        yaws=[r['turning']['shoulder_line_yaw']['gait_tracking_error_deg']-
              b['turning']['shoulder_line_yaw']['gait_tracking_error_deg'] for r,b in pairs]
        pelvis=np.mean([r['turning']['pelvis_yaw']['gait_tracking_error_deg']-
                        b['turning']['pelvis_yaw']['gait_tracking_error_deg'] for r,b in pairs])
        excess.extend([difference('slip_m_s')/.00035,difference('touchdown_m_s')/.006,
                       difference('head_fast_deg')/.002,difference('arm_tracking_deg')/.18,pelvis/.12])
        improvements.append(np.mean(yaws))
    worst=float(max(excess));yaw=float(np.mean(improvements))
    return (int(worst>1.),worst if worst>1. else yaw,yaw)


def main():
    torch.set_num_threads(1)
    d=OUT/'heading-arms-r99';robot,motions,cases,_=bundle(d)
    assert all(cases[k].split in ('train','retention') for k in DEV)
    seeds=list(range(931101,931109))
    heads=[d/f'{i}-policy.pt' for i in range(5)]
    key=dict(policies=[digest(p) for p in heads],seeds=seeds,script=digest(Path(__file__)))
    path=d/'training.json'
    record=json.loads(path.read_text()) if path.exists() else dict(key=key,trials={})
    assert record['key']==key
    trials=record['trials']
    def run(i,starts):
        policy=torch.jit.load(str(heads[i])).eval();rows=trials.setdefault(str(i),{})
        for seed in starts:
            xy,yaw=draw_offsets(np.random.default_rng(seed),1)
            for name in DEV:
                case=cases[name];k=f'{seed}-{name}'
                if k in rows:
                    assert (rows[k]['xy'],rows[k]['yaw'])==(xy[0].tolist(),float(yaw[0]))
                    continue
                clip=next(j for j,c in enumerate(motions.cases) if c.identity==case.identity)
                row=measure_trial(policy,robot,motions,case,clip,d,name,seed,xy[0],yaw[0],True,True)
                rows[k]=dict(case=name,**row);atomic_json(path,record)
        print(i,len(rows),'full training episodes',flush=True)
    def score(i,count):
        keys=[f'{s}-{n}' for s in seeds[:count] for n in DEV]
        return quality([trials[str(i)][k] for k in keys],[trials['0'][k] for k in keys])
    for i in range(5):run(i,seeds[:3])
    finalists=[0,*sorted(range(1,5),key=lambda i:score(i,3))[:2]]
    for i in finalists:run(i,seeds)
    scores={i:score(i,8) for i in finalists}
    winner=min(finalists,key=scores.get)
    atomic_json(d/'selection.json',dict(winner=winner,policy_sha=digest(heads[winner]),scores=scores,
                training_sha=digest(path),gains=json.loads((d/f'{winner}-sources.json').read_text())['gains']))
    print(winner,scores,flush=True)


if __name__=='__main__':
    main()

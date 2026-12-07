"""Project the locally improved actions into the existing actor's last layer."""
import argparse
from pathlib import Path

import numpy as np
import torch

from pole_task.source_profile import source_goal_features
from pole_task.source_runtime import source_nominal_context
from refine import NaturalActor
from screen import DEV, OUT, atomic_json, bundle, digest
from search import read
from supermimic.checkpoint import atomic_save


def policy_inputs(data, case, states):
    robot,motions=data[:2]
    clip=next(i for i,c in enumerate(motions.cases) if c.identity==case.identity)
    t=torch.arange(len(states))
    ctx=source_nominal_context(robot,torch.from_numpy(case.poles_xy)[None]).expand(len(t),-1)
    obs=robot.observation(states,ctx)
    history=obs[(t[:,None]+torch.arange(-9,1)).clamp_min(0)]
    goal=source_goal_features(robot,motions.sequence(torch.full_like(t,clip),t,torch.arange(1,11)),states)
    return history,goal


def samples(directory,data,policy,records):
    cases=data[2]
    rows={}
    for name in DEV:
        case=cases[name]
        path=directory/f'{name}.npz'
        assert case.split in ('train','retention') and digest(path)==records[name]['replay_sha256']
        with np.load(path) as f:
            states=torch.from_numpy(f['state'][:-1])
            actions=torch.from_numpy(f['actions'])
        history,goal=policy_inputs(data,case,states)
        with torch.no_grad():
            torch.testing.assert_close(policy(history,goal),actions,atol=3.e-4,rtol=1.e-4)
            x=policy.head[:-1](policy.inputs(history,goal)).double().numpy()
        y=np.zeros((len(actions),12))
        for event in records[name]['events']:
            leg=slice(6*event['foot'],6*event['foot']+6)
            b=event['begin']
            y[b:b+5,leg]+=np.array([.5,1.,1.,.65,.30])[:,None]*event['correction']
        rows[name]=(x,y)
    return rows


def fit(rows):
    x,y=map(np.concatenate,zip(*rows))
    center=x.mean(0)
    scale=x.std(0).clip(.02)
    design=np.column_stack([np.ones(len(x)),(x-center)/scale])
    penalty=np.eye(design.shape[1])*len(x)*.012
    weights=[]
    for side in range(2):
        target=y[:,6*side:6*side+6]
        weight=1+3*(np.linalg.norm(target,axis=1)>0)
        lhs=design.T*weight
        weights.append(np.linalg.solve(lhs@design+penalty,lhs@target))
    w=np.hstack(weights)
    matrix=w[1:]/scale[:,None]
    return matrix,w[0]-center@matrix


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('head',type=Path);p.add_argument('replays')
    p.add_argument('events');p.add_argument('out');p.add_argument('--more',nargs='*',default=[]);a=p.parse_args()
    d=OUT/a.out;d.mkdir(exist_ok=True)
    data=bundle(d);torch.set_num_threads(1)
    blob=torch.load(a.head,weights_only=True)
    policy=NaturalActor(data,True).eval();policy.load_head(blob)
    records=read(OUT/a.events/'events.json')
    rows=samples(OUT/a.replays,data,policy,records)
    origins={a.events:digest(OUT/a.events/'events.json')}
    for name in a.more:
        group=OUT/name
        origin=read(group/'training-traces/origins.json')
        assert origin['head_sha256']==digest(a.head)
        extra=samples(group/'training-traces',data,policy,read(group/'events.json'))
        rows={k:tuple(np.concatenate(v) for v in zip(rows[k],extra[k])) for k in DEV}
        origins[name]=digest(group/'events.json')
    cv={}
    for name,(x,y) in rows.items():
        w,b=fit([v for k,v in rows.items() if k!=name])
        pred=x@w+b
        active=np.linalg.norm(y,axis=1)>0
        cv[name]=dict(active_frames=int(active.sum()),total_frames=len(y),
                      active_rms_unchanged=float(np.mean(y[active]**2)**.5),
                      active_rms_predicted=float(np.mean((y-pred)[active]**2)**.5),
                      non_event_rms=float(np.mean(pred[~active]**2)**.5))
    w,b=fit(list(rows.values()))
    atomic_json(d/'heldout-fit.json',cv)
    print(cv)
    for pct in (40,75,100):
        head=dict(blob['head'])
        for key,delta in [('4.weight',w.T),('4.bias',b)]:
            head[key]=head[key]+torch.as_tensor(delta,dtype=head[key].dtype)*(pct/100)
        atomic_save(dict(blob,head=head),d/f'{pct}.pt')
        atomic_json(d/f'{pct}-sources.json',dict(parent_sha256=digest(a.head),
                    training_events_sha256=origins,fraction=pct/100))

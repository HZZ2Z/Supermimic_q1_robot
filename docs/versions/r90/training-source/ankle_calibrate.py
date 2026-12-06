"""Tune swing and stance ankle damping on complete training routes with paired starts."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter,sosfiltfilt
from torch import nn

from ankle_damping import AnkleDamping
from pole_task.source_runtime import run_source_episode
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,bundle,digest,metrics,trace
from start_offset import OffsetEnvironment,draw_offsets
from support_height import support_features


class Support(nn.Module):
    def __init__(self,w):
        super().__init__()
        self.register_buffer('weight',w)

    def forward(self,h):
        return (support_features(h)@self.weight).sigmoid()


def quality(rows,baseline):
    def route_means(seq,name):
        data=[r for r in seq if r['case']==name]
        return np.mean([[r[k] for k in ('slip','landing','head','ankle')] for r in data],axis=0)
    failed=sum(not r['complete'] for r in rows)
    if failed:return (2,float(failed),0.)
    base=np.stack([route_means(baseline,n) for n in DEV])
    delta=np.stack([route_means(rows,n) for n in DEV])-base
    excess=float((delta[:,:3]/[.0003,.005,.002]).max())
    ankle=float(np.mean(delta[:,3]/base[:,3]))
    return (int(excess>1),excess if excess>1 else ankle,ankle)


def main():
    torch.set_num_threads(1)
    d=OUT/'ankle-calibration-r86';d.mkdir(exist_ok=True)
    parent=OUT/'landing-reviewed-r78/policy.pt'
    src=OUT/'waist-response-r64/150.pt'
    robot,motions,cases,_=data=bundle(d)
    assert all(cases[k].split in ('train','retention') for k in DEV)
    actor=NaturalActor(data,True).eval()
    w=torch.load(src,weights_only=True)['support_fit']
    support=torch.jit.trace(Support(w),(torch.zeros(1,10,78),)).eval()
    gains=[(0,0),(.005,.005),(.010,.010),(.010,0),(0,.010),(.005,.010),(.010,.005)]
    seeds=list(range(907101,907109))
    source=dict(parent=digest(parent),support_source=digest(src),gains=list(map(list,gains)),
                seeds=seeds,script=digest(Path(__file__)),implementation=digest(Path(__file__).with_name('ankle_damping.py')))
    path=d/'training.json'
    report=json.loads(path.read_text()) if path.exists() else dict(source=source,trials={})
    assert report['source']==source
    trials=report['trials']
    filt=butter(4,4,fs=50,btype='highpass',output='sos')
    def make(i):
        swing,stance=gains[i]
        return torch.jit.script(AnkleDamping(torch.jit.load(str(parent)),swing,robot.action_scale,
                    actor.base.lower,actor.base.upper,support,stance).eval())
    def evaluate(i,starts):
        policy=make(i);rows=trials.setdefault(str(i),{})
        for seed in starts:
            xy,yaw=draw_offsets(np.random.default_rng(seed),1)
            for name in DEV:
                key=f'{seed}-{name}'
                if key in rows:continue
                case=cases[name];clip=next(j for j,c in enumerate(motions.cases) if c.identity==case.identity)
                xml=d/f'{name}.xml'
                env=OffsetEnvironment(case,xml,robot,seed=seed,offset_xy=xy[0],yaw_deg=yaw[0])
                ep=run_source_episode(policy,robot,motions,case,clip,xml,start_frame=0,seed=seed,environment=env)
                row=dict(case=name,seed=seed,xy=xy[0].tolist(),yaw=float(yaw[0]),complete=ep.result['route_success'],steps=ep.steps)
                if ep.steps>=64:
                    q=ep.states[:,:29];ref=case.qpos[:len(q)]
                    idx=[11,12,17,18]
                    ankle=sosfiltfilt(filt,np.rad2deg(q[:,idx]-ref[:,idx]),axis=0)[25:-25]
                    row.update(slip=ep.result['foot_slip_mean_m_s'],landing=ep.result['foot_slip_phases']['touchdown']['slip_mean_m_s'],
                        head=metrics(trace(q,ref,env.model))['highpass4_rms'][0],ankle=float(np.sqrt((ankle**2).mean())))
                rows[key]=row;atomic_json(path,report)
        print(i,gains[i],len(rows),flush=True)
    def rank(i,n):
        rows=[r for r in trials[str(i)].values() if r['seed'] in seeds[:n]]
        base=[r for r in trials['0'].values() if r['seed'] in seeds[:n]]
        assert len(base)==len(rows)==n*len(DEV) and all(r['complete'] for r in base)
        return quality(rows,base)
    for i in range(len(gains)):evaluate(i,seeds[:3])
    finalists=[0,*sorted(range(1,len(gains)),key=lambda i:rank(i,3))[:2]]
    for i in finalists:evaluate(i,seeds)
    scores={i:rank(i,8) for i in finalists};winner=min(finalists,key=scores.get)
    atomic_json(d/'selection.json',dict(winner=winner,gains=gains[winner],scores=scores,training_sha=digest(path)))
    if winner:
        policy=make(winner);tmp=d/'selected.tmp';policy.save(str(tmp));tmp.replace(d/'selected-policy.pt')
    print(winner,gains[winner],scores,flush=True)


if __name__=='__main__':
    main()

"""Measure the first second of all four training routes at paired perturbed starts."""
import argparse
from pathlib import Path

import numpy as np
import torch

from pole_task.source_runtime import run_source_episode
from refine import NaturalActor
from screen import OUT, DEV, atomic_json, bundle, digest
from start_height import measures
from start_offset import draw_offsets, OffsetEnvironment


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('heads',nargs='+',type=Path)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--count',type=int,default=8)
    a=p.parse_args()
    if a.count<=0: p.error('count must be positive')
    torch.set_num_threads(1)
    data=bundle(OUT/'support-height-r21')
    robot,motions,cases,_=data
    for head in a.heads:
        d=head.parent/f'startup-{head.stem}-{a.seed}-{a.count}'
        d.mkdir(exist_ok=True)
        actor=NaturalActor(data,True).eval()
        actor.load_head(torch.load(head,weights_only=True))
        rows={}
        for k in DEV:
            case=cases[k]
            ix=next(i for i,c in enumerate(motions.cases) if c.identity==case.identity)
            rows[k]=[]
            for seed in range(a.seed,a.seed+a.count):
                xy,yaw=draw_offsets(np.random.default_rng(seed),1)
                xml=d/f'{k}.xml'
                env=OffsetEnvironment(case,xml,robot,seed=seed,offset_xy=xy[0],yaw_deg=yaw[0])
                ep=run_source_episode(actor,robot,motions,case,ix,xml,start_frame=0,seed=seed,environment=env,max_steps=50)
                row=dict(seed=seed,xy=xy[0].tolist(),yaw=float(yaw[0]),steps=ep.steps,
                         slip_m_s=ep.result['foot_slip_mean_m_s'],fall=ep.result['fall'],collision=ep.result['pole_collision'])
                if ep.steps>=25:
                    row.update(measures(ep.states,case.qpos))
                rows[k].append(row)
        atomic_json(d/'rows.json',dict(head_sha256=digest(head),routes=rows))
        print(head.parent.name,head.stem,[(k,len(v),round(np.mean([r.get('worst_below_cm',np.nan) for r in v]),2)) for k,v in rows.items()],flush=True)

"""Tune existing coronal feedback weights with constrained closed-loop trajectories."""
import json

import mujoco as mj
import numpy as np
import torch

from coronal import correct
from foot_wrenches import instrument
from height_search import starts, evaluate
from pole_task import COURSE_ROOT
from pole_task.source_playback import load_course_bundle
from ppo import ParallelCourse
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,digest
from supermimic.checkpoint import atomic_save


def main():
    d=OUT/'coronal-search-r42';d.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    cfg=json.loads((COURSE_ROOT/'pole_task/config-scratch-b.json').read_text())
    cfg['evaluation_case_ids']=[]
    atomic_json(d/'train-config.json',cfg)
    data=load_course_bundle(d/'train-config.json',d/'refs',cache_dir=d/'cache')
    assert set(data[2])==set(DEV)
    src=OUT/'liftoff-head-r38/100.pt'
    donor=OUT/'pelvis-coronal-r40/weights.pt'
    blob=torch.load(src,weights_only=True)
    actor=NaturalActor(data,True).eval();actor.load_head(blob)
    assert actor.coronal_gain==0
    basis=torch.zeros(5,11,2)
    basis[0]=torch.load(donor,weights_only=True)
    basis[1,4,0]=basis[2,4,1]=.75
    basis[3,6,0]=basis[4,6,1]=3.
    def action(actor,h,g,weights):
        raw=actor(h,g)
        legs=correct(h,g,raw[:,:12],actor.support_fit,weights,1.,actor.base.lower,actor.base.upper)
        return torch.cat((legs,raw[:,12:]),1)
    rng=np.random.default_rng(512112)
    center=np.zeros(5)
    records=[]
    sim=ParallelCourse(*data[:3],d,16*len(DEV)*3,5,'cpu',force_slip=True)
    sim.models=[instrument(d,c.case_id,m) for c,m in zip(sim.cases,sim.models)]
    sim.buffers=[mj.MjData(sim.models[0]) for _ in sim.buffers]
    scenarios=starts(data,sim)
    try:
        for generation,radius in enumerate((1.,.8,.6,.4,.25,.15)):
            dirs=np.vstack((np.eye(5),rng.normal(size=(2,5))))
            dirs/=np.linalg.norm(dirs,axis=1)[:,None]
            coeff=np.vstack((np.zeros(5),center,center+radius*dirs,center-radius*dirs)).clip(-2.5,2.5)
            weights=torch.einsum('gi,ijk->gjk',torch.tensor(coeff,dtype=basis.dtype),basis)
            m=evaluate(sim,actor,weights.numpy(),None,scenarios,action_fn=action)
            feasible=np.ones(len(coeff),dtype=bool)
            for k,limit in [('slip',.001),('legs',.10),('height',.04),('worst',.09),('xy',.18),('torso',.12)]:
                feasible &= m[k].mean(1)<=m[k][0].mean()+limit
            feasible &= (m['slip']<=m['slip'][0]+.008).all(1)
            cost=.60*m['pelvis'].mean(1)/m['pelvis'][0].mean()+.40*m['fast'].mean(1)/m['fast'][0].mean()
            assert np.isfinite(cost).all() and feasible[0]
            win=int(np.where(feasible,cost,np.inf).argmin())
            center=coeff[win]
            records.append(dict(generation=generation,radius=radius,weights=coeff.tolist(),feasible=feasible.tolist(),
                                scores=cost.tolist(),selected=win,metrics={k:v.tolist() for k,v in m.items()}))
            atomic_json(d/'search.json',dict(source_sha256=digest(src),basis_sha256=digest(donor),rounds=records))
            print(generation,center.round(2),round(cost[win],3),round(m['slip'][win].mean(),4),flush=True)
        for pct in (50,100):
            w=torch.einsum('i,ijk->jk',torch.tensor(center,dtype=basis.dtype),basis)
            atomic_save(dict(blob,coronal_weights=w,coronal_gain=pct/100),d/f'{pct}.pt')
            atomic_json(d/f'{pct}-sources.json',dict(parent_sha256=digest(src),search_sha256=digest(d/'search.json'),gain=pct/100))
    finally:
        sim.workers.close()


if __name__=='__main__':
    main()

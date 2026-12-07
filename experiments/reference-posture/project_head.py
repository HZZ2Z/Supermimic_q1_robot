"""Search paired PPO and contact-label updates in the existing action head."""
import json

import mujoco as mj
import numpy as np
import torch
from torch.nn.functional import linear

from foot_wrenches import instrument
from height_search import evaluate, starts
from pole_task import COURSE_ROOT
from pole_task.source_playback import load_course_bundle
from ppo import ParallelCourse
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,digest
from supermimic.checkpoint import atomic_save


def head_directions(blob):
    pairs=[('pelvis-ppo-r41-3.2/750150','pelvis-ppo-r41-0.8/750150'),
           ('pelvis-slip-ppo-r44-2.5/750150','pelvis-slip-ppo-r44-1.0/750150'),
           ('liftoff-head-r38/100','hip-roll-distill-r35/40'),
           ('pelvis-ppo-r41-0.8/750150','pelvis-coronal-r40/100')]
    changes=[];hashes={}
    for pair in pairs:
        paths=[OUT/(name+'.pt') for name in pair]
        a,b=[torch.load(p,weights_only=True)['head'] for p in paths]
        for k in blob['head']:
            if not k.startswith('4.'):
                assert torch.equal(a[k],b[k]) and torch.equal(a[k],blob['head'][k])
        changes.append((a['4.weight']-b['4.weight'],a['4.bias']-b['4.bias']))
        hashes.update({str(p.relative_to(OUT)):digest(p) for p in paths})
    dw,db=map(torch.stack,zip(*changes))
    return dw,db,pairs,hashes


def merged(blob,dw,db,co):
    co=torch.tensor(co,dtype=dw.dtype)
    head=dict(blob['head'])
    head['4.weight']=head['4.weight']+torch.einsum('k,kij->ij',co,dw)
    head['4.bias']=head['4.bias']+co@db
    return dict(blob,head=head)



def main():
    torch.set_num_threads(1)
    d=OUT/'projected-head-r48';d.mkdir(exist_ok=True)
    cfg=json.loads((COURSE_ROOT/'pole_task/config-scratch-b.json').read_text())
    cfg['evaluation_case_ids']=[]
    atomic_json(d/'train-config.json',cfg)
    data=load_course_bundle(d/'train-config.json',d/'refs',cache_dir=d/'cache')
    assert set(data[2])==set(DEV)
    src=OUT/'coronal-cross-r45/10100.pt'
    blob=torch.load(src,weights_only=True)
    actor=NaturalActor(data,True).eval();actor.load_head(blob)
    dw,db,pairs,hashes=head_directions(blob)

    def action(actor,h,g,coeff):
        base=actor.prior(h,g)
        hidden=actor.head[:-1](actor.inputs(h,g))
        delta=linear(hidden,dw.flatten(0,1),db.flatten()).reshape(len(h),len(pairs),12)
        legs=actor.leg_action(h,g,base,actor.head[-1](hidden)+(delta*coeff[:,:,None]).sum(1))
        return torch.cat((legs,base[:,12:]),1)

    sim=ParallelCourse(*data[:3],d,16*len(DEV)*4,5,'cpu',force_slip=True)
    sim.models=[instrument(d,c.case_id,m) for c,m in zip(sim.cases,sim.models)]
    sim.buffers=[mj.MjData(sim.models[0]) for _ in sim.buffers]
    scenarios=starts(data,sim,source=src.parent/'eval-10100',offset=OUT/'liftoff-offset-753101/training-traces')
    route=np.asarray([sim.cases[s[0]].case_id for s in scenarios])
    natural=[route==name for name in ('nominal-01','straight')]
    center=np.zeros(4);rng=np.random.default_rng(512118);rounds=[]
    try:
        for iteration,step in enumerate((1.,.8,.55,.35,.20,.10)):
            directions=np.vstack([np.eye(4),rng.normal(size=(3,4))])
            directions/=np.linalg.norm(directions,axis=1)[:,None]
            co=np.vstack((np.zeros(4),center,center+step*directions,center-step*directions)).clip(-2,2)
            m=evaluate(sim,actor,co,None,scenarios,action_fn=action)
            valid=np.ones(len(co),dtype=bool)
            for which in natural:
                for key,tolerance in [('head_fast',.005),('legs',.10),('pelvis',.10),('torso',.10)]:
                    v=m[key][:,which].mean(1)
                    valid &= v<=v[0]+tolerance
            for name in DEV:
                slip=m['slip'][:,route==name].mean(1)
                valid &= slip<=slip[0]+(.0008 if name=='left_turn' else .0025)
            for key,tolerance in [('worst',.10),('xy',.15)]:
                v=m[key].mean(1)
                valid &= v<=v[0]+tolerance
            cost=np.mean([m[key][:,mask].mean(1)/m[key][0,mask].mean()
                          for mask in natural for key in ('head_fast','pelvis')],axis=0)
            assert valid[0] and np.isfinite(cost).all()
            win=int(np.where(valid,cost,np.inf).argmin());center=co[win]
            rounds.append(dict(parameters=co.tolist(),valid=valid.tolist(),cost=cost.tolist(),winner=win,
                               metrics={k:v.tolist() for k,v in m.items()}))
            atomic_json(d/'search.json',dict(pairs=pairs,hashes=hashes,rounds=rounds,
                        source_sha256=digest(src),scenarios=[(str(k),s[1]) for k,s in zip(route,scenarios)]))
            print(iteration,center.round(2),round(cost[win],3),int(valid.sum()),flush=True)
        other=NaturalActor(data,True).eval()
        h=sim.history[:8];g=sim.inputs()[1][:8]
        for pct in (50,100):
            c=center*pct/100;state=merged(blob,dw,db,c);other.load_head(state)
            with torch.no_grad():
                torch.testing.assert_close(action(actor,h,g,h.new_tensor(c).expand(len(h),-1)),other(h,g),atol=2e-6,rtol=2e-6)
            atomic_save(state,d/f'{pct}.pt')
            atomic_json(d/f'{pct}-sources.json',dict(parent_sha256=digest(src),parameters=c.tolist(),search_sha256=digest(d/'search.json')))
    finally:
        sim.workers.close()


if __name__=='__main__':
    main()

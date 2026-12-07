"""Collect student turn states before balance loss, with a matched phase control."""
import argparse
from pathlib import Path

import numpy as np
import torch

from contact_residual import physical_states
from pole_task.source_runtime import run_source_episode,source_nominal_context
from pole_task.physics_student import horizontal_velocity
from refine import NaturalActor
from screen import OUT,atomic_json,bundle,digest
from search import read
from start_offset import OffsetEnvironment,draw_offsets


def projected_error(h,g):
    up=-h[:,-1,47:50]
    reference_velocity=3*g[:,29:32]
    position=g[:,:3]-.02*reference_velocity
    future_error=position+.20*(reference_velocity-horizontal_velocity(h,reference_velocity))
    return future_error-(future_error*up).sum(1,keepdim=True)*up


def route_risk(h,g):
    planar=projected_error(h,g)
    # In the matched training states the median projected errors were 5.2 and 17.4 cm.
    x=((planar.norm(dim=1,keepdim=True)-.05)/.10).clamp(0,1)
    return x.square()*(3-2*x)


def lateral_placement(h,g,legs,support,gain,lower,upper):
    from support_height import support_features
    up=-h[:,-1,47:50]
    forward=torch.zeros_like(up);forward[:,0]=1
    lateral=torch.nn.functional.normalize(torch.linalg.cross(up,forward),dim=1)
    # Place the swing foot towards excess lateral motion, to brake it on contact.
    drift=-(projected_error(h,g)*lateral).sum(1)
    metres=drift.sign()*(drift.abs()-.02).clamp_min(0)
    angle=(gain*metres/.34).clamp(-.09,.09)
    left=(support_features(h)@support).sigmoid()
    swing=torch.stack((1-left,left),1).square()
    shift=2*angle[:,None]*swing
    ids=[1,5,7,11]
    result=legs.clone()
    result[:,ids]=(legs[:,ids]+torch.stack((shift,-shift),-1).flatten(1)).clamp(lower[ids],upper[ids])
    return result


class RightTurnRestarts:
    def __init__(self,path,group,seed):
        with np.load(path) as f:
            self.state=f[group+'_state'];self.frame=f[group+'_frame']
            self.action=torch.from_numpy(f[group+'_action']);self.history=torch.from_numpy(f[group+'_history'])
        n=len(self.state)
        assert n>0 and self.state.shape==(n,58) and self.history.shape==(n,10,78)
        assert self.frame.shape==(n,) and self.action.shape==(n,22)
        self.rng=np.random.default_rng(seed)
        self.restarted=0

    def restart(self,sim,ids,probability):
        right=next(i for i,c in enumerate(sim.cases) if c.case_id=='right_turn')
        ids=ids[sim.clip[ids]==right]
        ids=ids[self.rng.random(len(ids))<probability]
        if len(ids):
            choice=self.rng.integers(len(self.state),size=len(ids))
            sim.state[ids],sim.frame[ids]=self.state[choice],self.frame[choice]
            sim.previous[ids],sim.history[ids]=self.action[choice],self.history[choice]
            self.restarted+=len(ids)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seed',type=int,default=805101)
    parser.add_argument('--count',type=int,default=40)
    args=parser.parse_args()
    if args.count<4:parser.error('Need at least four distinct training starts')
    torch.set_num_threads(1)
    head=OUT/'coronal-cross-r45/10100.pt'
    d=OUT/f'right-recovery-r56-{args.seed}-{args.count}';d.mkdir(exist_ok=True)
    data=bundle(d);robot,motions,cases,_=data
    case=cases['right_turn']
    assert case.split in ('train','retention')
    clip=next(i for i,c in enumerate(motions.cases) if c.identity==case.identity)
    actor=NaturalActor(data,True).eval();actor.load_head(torch.load(head,weights_only=True))
    log=d/'origins.json'
    report=read(log) if log.exists() else dict(head_sha256=digest(head),runs=[])
    assert report['head_sha256']==digest(head)
    rows=report['runs']
    for i in range(args.count):
        seed=args.seed+i
        path=d/f'{seed}.npz'
        if i<len(rows):
            assert rows[i]['seed']==seed and rows[i]['trace_sha256']==digest(path)
            continue
        xy,yaw=draw_offsets(np.random.default_rng(seed),1)
        xml=d/'right_turn.xml'
        env=OffsetEnvironment(case,xml,robot,seed=seed,offset_xy=xy[0],yaw_deg=yaw[0])
        ep=run_source_episode(actor,robot,motions,case,clip,xml,start_frame=0,seed=seed,environment=env)
        np.savez_compressed(path,state=ep.states)
        xy_error=np.linalg.norm(ep.states[:,:2]-case.qpos[:len(ep.states),:2],axis=1)
        rows.append(dict(seed=seed,xy=xy[0].tolist(),yaw_deg=float(yaw[0]),steps=ep.steps,success=ep.result['route_success'],
                         fall=ep.result['fall'],collision=ep.result['pole_collision'],max_xy_m=float(xy_error.max()),
                         trace_sha256=digest(path)))
        atomic_json(log,report)
    hard=[r for r in rows if not r['success']]
    clean=[r for r in rows if r['success']]
    if not hard or not clean:
        print('No matched failure/success states in this training batch.',flush=True)
        return
    draws={};rng=np.random.default_rng(512157)
    chosen={}
    for label in ('hard','uniform'):
        bank=[];sources=[]
        for r in hard:
            for distance in (12,24,36,48):
                t=max(1,r['steps']-distance)
                trial=r if label=='hard' else clean[int(rng.integers(len(clean)))]
                with np.load(d/f"{trial['seed']}.npz") as f:
                    q=torch.from_numpy(f['state'][max(0,t-9):t+1])
                context=source_nominal_context(robot,torch.from_numpy(case.poles_xy)[None]).expand(len(q),-1)
                obs=robot.observation(q,context)
                hist=torch.cat((obs[:1].expand(10-len(q),-1),obs))
                bank.append((physical_states(q[-1:].numpy())[0],t,q[-1,57:79].numpy(),hist.numpy()))
                sources.append(dict(seed=trial['seed'],frame=t))
        for key,values in zip(('state','frame','action','history'),zip(*bank)):
            draws[label+'_'+key]=np.stack(values)
        chosen[label]=sources
    np.testing.assert_array_equal(draws['hard_frame'],draws['uniform_frame'])
    np.savez_compressed(d/'bank.npz',**draws)
    atomic_json(d/'bank.json',dict(origins_sha256=digest(log),bank_sha256=digest(d/'bank.npz'),
                                   failures=len(hard),successes=len(clean),sources=chosen))
    print(len(hard),'failed and',len(clean),'successful training starts;',len(chosen['hard']),'states per arm',flush=True)


if __name__=='__main__':
    main()

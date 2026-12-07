"""Fit reference-conditioned actuator corrections from our own simulated rollouts."""
import argparse
import json
import numpy as np
import torch

from screen import (DEV, OUT, PARENT, PARENT_SHA, ReferenceTracking, atomic_json, bundle,
                    digest, load_pole_actor, measure, mj, run_cases)
from pole_task.source_profile import source_goal_features
from pole_task.source_runtime import source_nominal_context
from pole_task.physics_student import torso_roll_feedback


def phase(goal):
    pts = goal.reshape(-1,10,57)[:,[0,4,9]]
    return torch.cat([pts[:,:,7:29], .8*pts[:,:,35:57]],dim=-1).flatten(1)


class ResidualPolicy(ReferenceTracking):
    def __init__(self, actor, lower, upper, gain):
        super().__init__(actor,lower,upper,1.,0.,True)
        self.gain = gain

    def prior(self, history, goal):
        u = super().forward(history,goal)
        target = (2*goal[:,7:29]+.30*goal[:,35:57]).clamp(self.lower,self.upper)
        u[:,13:] = target[:,13:]
        u[:,12] = (target[:,12]+1.5*torso_roll_feedback(history,goal)).clamp(self.lower[12],self.upper[12])
        return u

    def forward(self, history, goal):
        u = self.prior(history,goal)
        x = (phase(goal)-self.center)/self.scale
        dist,idx = torch.cdist(x,self.centers).topk(6,largest=False)
        correction = (self.labels[idx]*torch.softmax(-dist.square()/.9,dim=-1)[:,:,None]).sum(1)
        u[:,:12] = (u[:,:12]+self.gain*correction).clamp(self.lower[:12],self.upper[:12])
        return u


def init(data,gain):
    assert digest(PARENT)==PARENT_SHA
    actor,_=load_pole_actor(PARENT,'cpu')
    model=data[0].model
    lo,hi=2*(torch.tensor(model.jnt_range[1:].T.copy(),dtype=torch.float32)-data[0].default_q)
    return ResidualPolicy(actor,lo,hi,gain)


def fit(policy,data):
    robot,motions,cases,_=data
    src={'straight':'preview-h22-i2-lift0.033','nominal-01':'preview-h22-i2-lift0.018',
         'left_turn':'preview-h22-i2', 'right_turn':'preview-h22-i2-lift0.033-track'}
    keys,targets=[],[]
    provenance={}
    for name, folder in src.items():
        c=cases[name]
        assert c.split in ('train','retention') and name in DEV
        d=OUT/folder
        p=d/f'{name}.npz'
        with np.load(p) as f:
            states=torch.from_numpy(f['state'])
            actions=torch.from_numpy(f['actions'])
            assert np.array_equal(f['ref'],c.qpos)
        row=json.loads((d/f'{name}-row.json').read_text())
        n=len(actions) if row['route_success'] else len(actions)-35
        assert n>0
        clip=next(i for i,case in enumerate(motions.cases) if case.identity==c.identity)
        t=torch.arange(n)
        ctx=source_nominal_context(robot,torch.from_numpy(c.poles_xy)[None]).expand(n,-1)
        obs=robot.observation(states[:n],ctx)
        history=obs[(t[:,None]+torch.arange(-9,1)).clamp_min(0)]
        goal=source_goal_features(robot,motions.sequence(torch.full_like(t,clip),t,torch.arange(1,11)),states[:n])
        # Parent finite-difference ego velocity is computed across aligned pairs of public goal windows.
        from pole_task.physics_student import overlapping_goal_velocity
        vel=overlapping_goal_velocity(goal[(t-1).clamp_min(0)],goal)
        vel[0]=3*goal[0,29:32]
        h=history.clone()
        idx=[16,17,20,21]
        sat=h[...,idx].abs()>.5
        h[...,idx]=h[...,idx].clamp(-.5,.5)
        ix=[i+22 for i in idx]
        h[...,ix]=torch.where(sat,0.,h[...,ix])
        u=policy.actor(h,goal,vel if policy.actor.goal_velocity else None)
        keys.append(phase(goal))
        targets.append(actions[:n,:12]-u[:,:12])
        provenance[name]=dict(trace_sha256=digest(p),steps=n,source=folder)
    X=torch.cat(keys)
    center=X.mean(0)
    scale=X.std(0).clamp_min(.12)
    learned=dict(center=center,scale=scale,centers=(X-center)/scale,labels=torch.cat(targets))
    assert all(x.isfinite().all() for x in learned.values())
    torch.save(learned,OUT/'distilled.pt')
    atomic_json(OUT/'distilled-training.json',dict(parent=PARENT_SHA,training=provenance,sha256=digest(OUT/'distilled.pt')))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('fit','screen'))
    p.add_argument('gain',type=float,nargs='*')
    args=p.parse_args()
    data=bundle(OUT)
    torch.set_num_threads(1)
    with torch.no_grad():
        if args.stage=='fit':
            fit(init(data,1.),data)
            return
        for gain in args.gain:
            d=OUT/f'distill-{gain:g}'
            d.mkdir(exist_ok=True)
            policy=init(data,gain)
            for k,v in torch.load(OUT/'distilled.pt',weights_only=True).items():
                policy.register_buffer(k,v)
            rows=run_cases(policy,data,DEV,d,record=True)
            atomic_json(d/'rows.json',rows)
            atomic_json(d/'metrics.json',{k:measure(d,k) for k in DEV})
            print(gain,[(k,r['steps'],round(r['foot_slip_mean_m_s'],3)) for k,r in rows.items()],flush=True)


if __name__=='__main__':
    main()

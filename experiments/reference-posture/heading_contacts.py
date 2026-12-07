"""Measure when a heading correction changes foot slip from the same physical state."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
from mujoco import rollout
import numpy as np
import torch

from contact_residual import offset_traces, physical_states
from fit_contact_head import policy_inputs
from foot_wrenches import instrument,measured
from heading_probe import relative_heading
from make_labels import prediction_model
from pole_task.foot_contact import foot_slip_phase_metrics
from pole_task.physics_student import angle_delta
from pole_task.source_environment import SourcePoleEnvironment
from ppo import loaded_foot_model
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,bundle,digest
from support_height import support_features


def features(h,g,support):
    ref=relative_heading(h,g)
    change=angle_delta(ref[:,1],ref[:,0])
    error=angle_delta(ref[:,0],change)
    direction=-error.sign()
    p=(support_features(h)@support).sigmoid()
    prev=(support_features(h[:,:-2])@support).sigmoid()
    share=torch.stack((p,1-p),1)
    twist=.5*h[:,-1,[52,58]]-h[:,-1,[2,8]]
    rate=h[:,-1,[24,30]]
    bilateral=4*p*(1-p)
    demand=(share*twist).sum(1)*direction
    return torch.stack((error.abs(),bilateral,(p-prev).abs(),demand,(share*twist.abs()).sum(1),
                        direction*(share*rate).sum(1),direction*change,bilateral*error.abs(),
                        demand*(p-prev).abs()),1)


def yaw(q):
    w,x,y,z=np.moveaxis(q,-1,0)
    return np.arctan2(2*(x*y+w*z),w*w+x*x-y*y-z*z)


def collect(data,actors,src,out,active):
    robot,_,cases,_=data
    summary={}
    with TemporaryDirectory(dir=out) as scratch,rollout.Rollout(nthread=4) as workers:
        tmp=Path(scratch)
        for name in DEV:
            case=cases[name]
            assert case.split in ('train','retention')
            env=SourcePoleEnvironment(case,tmp/f'{name}.xml',robot,seed=1);env.reset(0)
            model=instrument(tmp,name,loaded_foot_model(env,tmp,prediction_model(env,tmp)))
            buffers=[mj.MjData(model) for _ in range(4)]
            file=src/f'{name}.npz'
            with np.load(file) as f:
                state=torch.from_numpy(f['state'][:-1])
                ref=yaw(f['ref'][:len(state)+1,3:7]);recorded=f['actions']
            h,g=policy_inputs(data,case,state)
            with torch.no_grad():
                actions=[a(h,g) for a in actors]
                torch.testing.assert_close(actions[active],torch.from_numpy(recorded),atol=3e-4,rtol=1e-4)
                delta=(actions[1]-actions[0]).numpy()
                x=features(h,g,actors[0].support_fit).numpy()
            assert np.count_nonzero(np.delete(delta,[2,8],axis=1))==0
            physical=physical_states(state.numpy())
            n=8
            # A short, tapered change uses the same recorded continuation for both arms.
            taper=np.array([1.,1.,.65,.30,0.,0.,0.,0.])[None,:,None]
            ticks=np.arange(0,len(state)-n,3);metrics=[]
            for part in np.array_split(ticks,max(1,int(np.ceil(len(ticks)/16)))):
                ix=part[:,None]+np.arange(n)
                ctrl=recorded[ix][None]+(np.arange(2)-active)[:,None,None,None]*taper*delta[ix][None]
                u=(env.zero+env.action_scale*ctrl).clip(model.jnt_range[1:,0],model.jnt_range[1:,1])
                states,sensors=workers.rollout(model,buffers,np.tile(physical[part],(2,1)),
                        np.repeat(u.reshape(-1,n,22),env.decimation,axis=1))
                load,speed=measured(sensors)
                dist=(load*speed).sum((1,2)).reshape(2,-1)*model.opt.timestep*1000
                contact=load.sum((1,2)).reshape(2,-1)*model.opt.timestep
                landing=[]
                for mask,velocity in zip(load,speed):
                    samples=np.zeros((*mask.shape,4))
                    samples[...,0]=mask
                    samples[...,1]=mask*velocity
                    phase=foot_slip_phase_metrics(samples,model.opt.timestep)['touchdown']
                    seconds=sum(phase['contact_time_s'])
                    landing.append((seconds*(phase['slip_mean_m_s'] or 0.)*1000,seconds))
                landing=np.asarray(landing).reshape(2,len(part),2)
                actual=yaw(states[:,env.decimation-1::env.decimation,4:8]).reshape(2,len(part),n)
                error=actual-ref[ix+1]
                wrapped=np.arctan2(np.sin(error),np.cos(error))
                rms=np.rad2deg(np.sqrt((wrapped[:,:,2:]**2).mean(2)))
                metrics.append(np.column_stack((dist[1]-dist[0],rms[0]-rms[1],contact[1]-contact[0],
                                                landing[1]-landing[0])))
            y=np.concatenate(metrics)
            assert x.shape[1]==9 and y.shape==(len(ticks),5) and np.isfinite(y).all()
            path=out/f'{name}-windows.npz'
            np.savez_compressed(path,features=x[ticks],outcomes=y,ticks=ticks)
            summary[name]=dict(windows=len(y),replay_sha256=digest(file),samples_sha256=digest(path),
                               mean_extra_slip_mm=float(y[:,0].mean()),mean_yaw_improvement_deg=float(y[:,1].mean()),
                               both_improve=int(((y[:,0]<0)&(y[:,1]>0)).sum()))
            atomic_json(out/'windows.json',summary)
            print(name,len(y),np.round(y.mean(0),4),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('out')
    p.add_argument('--active',action='store_true');p.add_argument('--offset-seed',type=int)
    a=p.parse_args();torch.set_num_threads(1)
    d=OUT/a.out;d.mkdir(exist_ok=True);data=bundle(d)
    sources=[OUT/'coronal-cross-r45/10100.pt',OUT/'balanced-heading-r52/50.pt']
    actors=[NaturalActor(data,True).eval() for _ in sources]
    for actor,src in zip(actors,sources):actor.load_head(torch.load(src,weights_only=True))
    trace=OUT/a.source
    if a.offset_seed is not None:
        trace=d/'traces'
        offset_traces(data,sources[int(a.active)],a.offset_seed,trace)
    collect(data,actors,trace,d,int(a.active))

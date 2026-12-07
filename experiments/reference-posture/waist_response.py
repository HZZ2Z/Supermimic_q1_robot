"""Fit a causal waist correction using measured closed-loop impulse responses."""
import argparse
import json

import numpy as np
import torch
from scipy.signal import butter,sosfiltfilt

from contact_residual import physical_states
from fit_contact_head import policy_inputs
from pole_task import COURSE_ROOT
from pole_task.physics_student import angle_delta,observed_torso_roll,target_torso_roll
from pole_task.source_playback import load_course_bundle
from ppo import ParallelCourse
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,digest,measure,run_cases
from supermimic.checkpoint import atomic_save


def inputs(h,g):
    head=observed_torso_roll(h.flatten(0,1)).reshape(len(h),10)
    up=-h[:,-1,47:50]
    ref=target_torso_roll(up[:,None].expand(-1,3,-1).reshape(-1,3),g[:,:171].reshape(-1,57)).reshape(-1,3)
    ref_rate=angle_delta(ref[:,1],ref[:,0])
    ref_now=ref[:,0]-ref_rate
    rate=angle_delta(head[:,-1],head[:,-2])
    older=angle_delta(head[:,-2],head[:,-5])/3
    return torch.stack((angle_delta(head[:,-1],ref_now),rate-ref_rate,rate-older,
                        angle_delta(head[:,-1],head[:,-6])/5-ref_rate,
                        angle_delta(ref[:,2],ref[:,1])-ref_rate,
                        .02*(h[:,-1,44]-3*g[:,32]),.02*(h[:,-1,44]-h[:,-3,44]),
                        .5*h[:,-1,62]-h[:,-1,12],.02*(h[:,-1,34]-10*g[:,47])),1)


def highpass(x):
    return sosfiltfilt(butter(4,4,fs=50,btype='highpass',output='sos'),x,axis=0)


def effect(x,kernel):
    result=np.zeros((len(x)+1,x.shape[1]))
    for delay,gain in enumerate(kernel):
        result[delay+1:]+=gain*x[:len(x)-delay]
    return result


def contact_gradient(contact,ticks,x,slope,dt,amplitude):
    from pole_task.foot_contact import foot_slip_phase_metrics
    load,speed=(np.concatenate(v,axis=1) for v in zip(*contact))
    totals=[]
    for mask,v in zip(load,speed):
        samples=np.zeros((*mask.shape,4))
        samples[...,0]=mask;samples[...,1]=mask*v
        phases=foot_slip_phase_metrics(samples,dt)
        row=[(mask.sum()*dt,(mask*v).sum()*dt)]
        for name in ('touchdown','liftoff'):
            phase=phases[name];t=sum(phase['contact_time_s'])
            row.append((t,t*(phase['slip_mean_m_s'] or 0.)))
        totals.append(row)
    stats=np.asarray(totals).reshape(3,len(ticks),3,2)
    duration,distance=stats[1].sum(0).T
    assert np.all(duration>0)
    dtime,ddist=(stats[2]-stats[0]).transpose(2,0,1)/(2*amplitude)
    derivative=(ddist-dtime*(distance/duration))/duration
    return derivative.T@(x[ticks]*slope[ticks,None])


def fit(data,names,incremental=False,protect_contact=False):
    kernel=np.median(np.concatenate([data[k]['kernel'] for k in names]),axis=0)
    scale=np.sqrt(np.mean(np.concatenate([data[k]['x'] for k in names])**2,axis=0)).clip(.0001)
    matrices=[];targets=[]
    for k in names:
        x=data[k]['x']/scale
        response=effect(x*data[k]['slope'][:,None],kernel)
        fast=highpass(response)
        matrices.extend([fast[25:-25],.3*(response-fast)[25:-25],4*x[25:-25]])
        targets.extend([-highpass(data[k]['error'])[25:-25],np.zeros_like(fast[25:-25,0]),np.zeros(len(x)-50)])
    a=np.concatenate(matrices);y=np.concatenate(targets)
    normal=a.T@a
    hessian=normal+.005*np.trace(normal)/len(scale)*np.eye(len(scale))
    beta=np.linalg.solve(hessian,a.T@y)
    if protect_contact:
        from scipy.optimize import LinearConstraint,minimize
        gradients=np.vstack([data[k]['contact_gradient'] if k=='left_turn' else data[k]['contact_gradient'][:1] for k in names])/scale
        constraints=gradients/np.linalg.norm(gradients,axis=1,keepdims=True).clip(1e-12)
        target=beta.copy()
        hessian=hessian/np.mean(np.diag(hessian))
        solved=minimize(lambda z:.5*(z-target)@hessian@(z-target),np.zeros_like(beta),
                        jac=lambda z:hessian@(z-target),method='SLSQP',
                        constraints=[LinearConstraint(constraints,-np.inf,0.)],options={'ftol':1e-12,'maxiter':200})
        if not solved.success or np.any(constraints@solved.x>1e-7):
            raise ValueError(f'Contact-constrained waist fit failed: {solved.message}')
        beta=solved.x
    w=beta/scale
    commands=np.concatenate([data[k]['x']@w for k in names])
    limit=.020 if incremental else .035
    w*=min(1.,limit/max(np.quantile(abs(commands),.95),1e-10))
    return w,kernel


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--parent',default='coronal-cross-r45/10100.pt');p.add_argument('--run',default='waist-response-r64')
    p.add_argument('--length',type=int,default=12)
    p.add_argument('--measure-contacts',action='store_true')
    p.add_argument('--protect-contact',action='store_true')
    args=p.parse_args()
    if not 5<=args.length<=40:p.error('Require 0.1 to 0.8 seconds of response per pulse')
    if args.protect_contact and not args.measure_contacts:p.error('Contact protection needs measured responses')
    d=OUT/args.run;d.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    cfg=json.loads((COURSE_ROOT/'pole_task/config-scratch-b.json').read_text());cfg['evaluation_case_ids']=[]
    atomic_json(d/'train-config.json',cfg)
    data=load_course_bundle(d/'train-config.json',d/'refs',cache_dir=d/'cache')
    assert set(data[2])==set(DEV)
    parent=OUT/args.parent;source=parent.parent/f'eval-{parent.stem}'
    blob=torch.load(parent,weights_only=True)
    actor=NaturalActor(data,True).eval();actor.load_head(blob)
    old=blob.get('waist_response_weights',torch.empty(0)).double().numpy()*blob.get('waist_response_gain',0.)
    count=64 if args.measure_contacts else 24
    length=args.length;amplitude=.025
    sim=ParallelCourse(*data[:3],d,3*count,4,'cpu',force_slip=args.measure_contacts)
    if args.measure_contacts:
        from foot_wrenches import instrument,measured
        import mujoco as mj
        sim.models=[instrument(d,c.case_id,m) for c,m in zip(sim.cases,sim.models)]
        sim.buffers=[mj.MjData(sim.models[0]) for _ in sim.buffers]
    signs=torch.tensor([-1.,0.,1.]).repeat_interleave(count)
    collected={};identification={}
    try:
        for ci,case in enumerate(sim.cases):
            k=case.case_id
            with np.load(source/f'{k}.npz') as f:
                states=torch.from_numpy(f['state']);ref=f['ref'][:len(states)]
            h,g=policy_inputs(data,case,states)
            real=observed_torso_roll(h[:,-1]).rad2deg().numpy()
            from pelvis_labels import angles
            reference=angles(ref)[:,1]
            ticks=np.linspace(10,len(states)-length-2,count,dtype=int)
            ix=np.tile(ticks,3)
            sim.clip[:]=ci;sim.frame[:]=ix
            sim.state=physical_states(states[ix].numpy())
            sim.previous=states[ix,57:79].clone();sim.history=h[ix].clone()
            kernel=[];replay_errors=[];contact=[]
            for j in range(length):
                _,goal,_,_=sim.inputs();act=actor(sim.history,goal)
                if j==0:
                    neutral=act[:,12].clone()
                    act[:,12]=(neutral+signs*amplitude).clamp(actor.base.lower[12],actor.base.upper[12])
                    torch.testing.assert_close(act[:,12]-neutral,signs*amplitude,atol=2e-7,rtol=0)
                ctrl=np.repeat((sim.zero+sim.scale*act.numpy())[:,None],sim.decimation,axis=1)
                trajectory,sensors=sim.workers.rollout(sim.models[ci],sim.buffers,sim.state,ctrl)
                if args.measure_contacts:contact.append(measured(sensors))
                sim.state=trajectory[:,-1].copy();sim.previous=act;sim.frame+=1
                new,_,_,context=sim.inputs()
                obs=sim.robot.observation(new,context)
                sim.history=torch.cat((sim.history[:,1:],obs[:,None]),1)
                roll=observed_torso_roll(obs).rad2deg().numpy().reshape(3,count)
                kernel.append((roll[2]-roll[0])/(2*amplitude))
                replay_errors.extend(abs(roll[1]-real[ticks+j+1]).tolist())
            kernels=np.stack(kernel,axis=1)
            x=inputs(h[:-1],g[:-1]).double().numpy()
            previous=x@old if old.size else np.zeros(len(x))
            slope=((.045-np.abs(previous))/.003).clip(0,1) if old.size else np.ones(len(x))
            collected[k]=dict(kernel=kernels,x=x,previous=previous,slope=slope,error=real-reference)
            identification[k]=dict(steps=ticks.tolist(),median_response=np.median(kernels,axis=0).tolist(),
                                   saturated_fraction=float(np.mean(abs(previous)>=.045)),
                                   median_replay_drift_deg=float(np.median(replay_errors)),max_replay_drift_deg=max(replay_errors))
            if args.measure_contacts:
                gradient=contact_gradient(contact,ticks,x,slope,sim.dt,amplitude)
                collected[k]['contact_gradient']=gradient
                identification[k]['contact_gradient']=gradient.tolist()
            print(k,'peak response frame',int(np.argmax(abs(np.median(kernels,axis=0))))+1,'median replay drift',round(np.median(replay_errors),5),flush=True)
    finally:
        sim.workers.close()
    cv={}
    for k,r in collected.items():
        w,kernel=fit(collected,[n for n in DEV if n!=k],bool(old.size),args.protect_contact)
        error=r['error']
        delta=(r['previous']+r['x']@w).clip(-.045,.045)-r['previous'].clip(-.045,.045)
        pred=error+effect(delta[:,None],kernel)[:,0]
        cv[k]=dict(baseline_fast_error_deg=float(np.mean(highpass(error)[25:-25]**2)**.5),
                   predicted_fast_error_deg=float(np.mean(highpass(pred)[25:-25]**2)**.5))
    w,kernel=fit(collected,DEV,bool(old.size),args.protect_contact)
    assert np.isfinite(w).all() and w.shape==(9,)
    atomic_save(torch.tensor(w).float(),d/'weights.pt')
    atomic_json(d/'fit.json',dict(source_sha256=digest(parent),amplitude=amplitude,response_frames=length,
                                 protect_contact=args.protect_contact,identification=identification,
                                 full_kernel=kernel.tolist(),weights_sha256=digest(d/'weights.pt'),leave_one_route_out=cv))
    for pct in (50,100,150):
        out=d/f'eval-{pct}';out.mkdir(exist_ok=True)
        weights=old+pct/100*w if old.size else w
        state=dict(blob,waist_response_weights=torch.tensor(weights).float(),waist_response_gain=1. if old.size else pct/100)
        atomic_save(state,d/f'{pct}.pt')
        atomic_json(d/f'{pct}-sources.json',dict(parent_sha256=digest(parent),fit_sha256=digest(d/'fit.json'),gain=pct/100))
        actor.load_head(state)
        rows=run_cases(actor,data,DEV,out,record=True)
        atomic_json(out/'rows.json',rows);m={k:measure(out,k) for k in DEV};atomic_json(out/'metrics.json',m)
        print(pct,[(k,round(m[k]['head_fast_deg'],3),round(rows[k]['foot_slip_mean_m_s'],4)) for k in DEV],flush=True)


if __name__=='__main__':main()

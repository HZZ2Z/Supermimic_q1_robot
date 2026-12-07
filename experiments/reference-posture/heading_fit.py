"""Fit three public yaw feedback gains from matched short closed-loop physics trials."""
import argparse
import json

import mujoco as mj
import numpy as np
import torch
from scipy.optimize import LinearConstraint,minimize

from contact_residual import physical_states
from fit_contact_head import policy_inputs
from foot_wrenches import instrument,measured
from heading_probe import relative_heading
from pole_task import COURSE_ROOT
from pole_task.foot_contact import foot_slip_phase_metrics
from pole_task.physics_student import angle_delta
from pole_task.source_playback import load_course_bundle
from ppo import ParallelCourse
from reference_brake import brake_direction
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,digest
from shoulder_heading import heading_errors
from support_height import support_features


def current(angles):
    return angle_delta(angles[:,0],angle_delta(angles[:,1],angles[:,0]))


def correction(h,g,w,support):
    left=(support_features(h)@support).sigmoid()
    share=torch.stack((left,1-left),1)
    hip=current(relative_heading(h,g))
    shoulder=current(heading_errors(h,g))
    return from_errors(shoulder,hip,w,share)


def from_errors(shoulder,hip,w,share):
    yaw=(-2*hip[:,None]*(w[:,1:2]*share+w[:,2:3]*(1-share))).clamp(-.16,.16)
    waist=(2*shoulder*w[:,0]).clamp(-.10,.10)
    return torch.cat((waist[:,None],yaw),1)


def arm_correction(h,g,w):
    error=2*current(heading_errors(h,g))[:,None]
    waist=(error*w[:,:1]).clamp(-.10,.10)
    arms=(error*w[:,1:]).clamp(-.05,.05)
    # Opposing shoulder pitch moves the hands fore and aft. Both shoulder-yaw axes use the same sign.
    return torch.cat((waist,arms[:,:1],-arms[:,:1],arms[:,1:],arms[:,1:]),1)


def contact_means(samples,dt,groups):
    load,speed=[np.concatenate(parts,axis=1) for parts in zip(*samples)]
    totals=[]
    for mask,velocity in zip(load,speed):
        arr=np.zeros((*mask.shape,4));arr[...,0]=mask;arr[...,1]=mask*velocity
        phase=foot_slip_phase_metrics(arr,dt)
        row=[(mask.sum()*dt,(mask*velocity).sum()*dt)]
        for part in (phase['touchdown'],phase['sustained_continuity']['reloading']):
            time=sum(part['contact_time_s'])
            row.append((time,time*(part['slip_mean_m_s'] or 0.)))
        totals.append(row)
    sums=np.asarray(totals).reshape(groups,-1,3,2).sum(1)
    assert (sums[:,:,0]>0).all()
    return sums[:,:,1]/sums[:,:,0]


def propose(records,amp):
    des=[];target=[];constraints=[];upper=[]
    for name,(err,slip) in records.items():
        jac=np.moveaxis((err[1:4]-err[4:7])/(2*amp),0,-1)
        weights=np.array([1.,.7,.45])
        des.append((jac*weights[:,None]).reshape(-1,3));target.append((-err[0]*weights).flatten())
        grad=(slip[1:4]-slip[4:7]).T/(2*amp)
        for ix,margin in ([(0,.00015),(1,.002),(2,.002)] if name=='left_turn' else [(0,.00015)]):
            constraints.append(grad[ix]/margin);upper.append(1.)
    a=np.concatenate(des);y=np.concatenate(target)
    h=a.T@a/len(a)+.1*np.eye(3);b=a.T@y/len(a)
    matrix=np.stack(constraints)
    fit=minimize(lambda w:.5*w@h@w-b@w,np.zeros(3),jac=lambda w:h@w-b,
                 bounds=[(-.20,.30),(-.20,.25),(-.25,.25)],method='SLSQP',
                 constraints=[LinearConstraint(matrix,-np.inf,upper)],options={'ftol':1e-12,'maxiter':200})
    assert fit.success and np.max(matrix@fit.x-np.array(upper))<1e-6,fit.message
    return fit.x


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--arm-reaction',action='store_true')
    parser.add_argument('--offset-seed',type=int)
    args=parser.parse_args()
    if args.offset_seed is not None and not args.arm_reaction:
        parser.error('Offset comparison requires arm-reaction mode')
    torch.set_num_threads(1)
    run='heading-arms-r97' if args.arm_reaction else 'heading-fit-r94'
    if args.offset_seed is not None:run+=f'-{args.offset_seed}'
    d=OUT/run;d.mkdir(exist_ok=True)
    config=json.loads((COURSE_ROOT/'pole_task/config-scratch-b.json').read_text());config['evaluation_case_ids']=[]
    atomic_json(d/'train-config.json',config)
    data=load_course_bundle(d/'train-config.json',d/'refs',cache_dir=d/'cache')
    assert set(data[2])==set(DEV)
    raw=OUT/'waist-closed-loop-r70/100.pt';actor=NaturalActor(data,True).eval()
    actor.load_head(torch.load(raw,weights_only=True))
    source=OUT/'swing-clearance-r89';group_count=7;n=36;length=18;amp=.12
    if args.arm_reaction:
        gains=np.array([[0.,0.,0.]]+[[.12,p,y] for p in (-.2,0.,.2) for y in (-.2,0.,.2)])
        group_count=len(gains)
    sim=ParallelCourse(*data[:3],d,group_count*n,4,'cpu',force_slip=True)
    sim.models=[instrument(d,c.case_id,m) for c,m in zip(sim.cases,sim.models)]
    sim.buffers=[mj.MjData(sim.models[0]) for _ in sim.buffers]
    clip_data={}
    yawids=[13,2,8];legids=[0,3,4,6,9,10]
    if args.arm_reaction:yawids=[13,14,18,16,20]
    try:
        for ci,case in enumerate(sim.cases):
            src=source/'eval-25'/f'{case.case_id}.npz'
            if args.offset_seed is not None:
                from pole_task.source_runtime import run_source_episode
                from start_offset import draw_offsets,OffsetEnvironment
                seed=args.offset_seed+ci;xy,yaw=draw_offsets(np.random.default_rng(seed),1)
                xml=d/f'offset-{case.case_id}.xml'
                env=OffsetEnvironment(case,xml,data[0],seed=seed,offset_xy=xy[0],yaw_deg=yaw[0])
                clip=next(i for i,c in enumerate(data[1].cases) if c.identity==case.identity)
                ep=run_source_episode(torch.jit.load(str(source/'25-policy.pt')).eval(),*data[:2],case,clip,xml,start_frame=0,seed=seed,environment=env)
                assert ep.result['route_success']
                src=d/f'{case.case_id}.npz';np.savez_compressed(src,state=ep.states,actions=ep.actions)
            with np.load(src) as f:states=torch.from_numpy(f['state']);actions=torch.from_numpy(f['actions'])
            h,_=policy_inputs(data,case,states)
            direction,_=brake_direction(sim.models[ci],case.qpos,sim.dt*sim.decimation,sim.scale,True)
            ticks=np.linspace(55,len(states)-length-2,n,dtype=int)
            assert len(np.unique(ticks))==n
            clip_data[case.case_id]=(ticks,physical_states(states.numpy()),states,h,actions,torch.from_numpy(direction[:,:,[0,3,4]]).float())

        def rollout(ci,case,gains):
            ticks,physical,states,hist,actions,clear=clip_data[case.case_id]
            ix=np.tile(ticks,group_count);sim.clip[:]=ci;sim.frame[:]=ix
            sim.state=physical[ix].copy();sim.previous=states[ix,57:79].clone();sim.history=hist[ix].clone()
            w=torch.as_tensor(gains,dtype=torch.float32).repeat_interleave(n,0)
            errors=[];samples=[]
            for t in range(length):
                _,g,_,_=sim.inputs();u=actor(sim.history,g)
                left=(support_features(sim.history)@actor.support_fit).sigmoid()
                gate=torch.stack((left,1-left),1)<=.125
                shift=.25*(gate[:,:,None]*clear[sim.frame]).flatten(1)
                u[:,legids]=(u[:,legids]+shift).clamp(actor.base.lower[legids],actor.base.upper[legids])
                if not t:
                    torch.testing.assert_close(u[:n],actions[ticks],atol=3e-4,rtol=1e-4)
                adjust=arm_correction(sim.history,g,w) if args.arm_reaction else correction(sim.history,g,w,actor.support_fit)
                u[:,yawids]=(u[:,yawids]+adjust).clamp(actor.base.lower[yawids],actor.base.upper[yawids])
                ctrl=np.repeat((sim.zero+sim.scale*u.numpy())[:,None],sim.decimation,axis=1)
                path,sensors=sim.workers.rollout(sim.models[ci],sim.buffers,sim.state,ctrl)
                samples.append(measured(sensors));sim.state=path[:,-1].copy();sim.previous=u;sim.frame+=1
                state,goal,_,ctx=sim.inputs()
                sim.history=torch.cat((sim.history[:,1:],sim.robot.observation(state,ctx)[:,None]),1)
                sh=current(heading_errors(sim.history,goal));pel=current(relative_heading(sim.history,goal))
                components=[sh,pel,angle_delta(sh,pel)]
                if args.arm_reaction:
                    ref=state.new_tensor(case.qpos[sim.frame,21:29])
                    components.append((state[:,21:29]-ref).square().mean(1).sqrt())
                errors.append(torch.stack(components,1).rad2deg().numpy())
            err=np.stack(errors[3:],axis=1).reshape(group_count,n,length-3,-1)
            return err,contact_means(samples,sim.dt,group_count)

        if args.arm_reaction:
            records={}
            for i,c in enumerate(sim.cases):
                err,slip=rollout(i,c,gains)
                records[c.case_id]=dict(rms_deg=np.sqrt((err**2).mean((1,2))).tolist(),slip_m_s=slip.tolist())
            report=dict(parent_sha=digest(source/'25-policy.pt'),raw_sha=digest(raw),gains=gains.tolist(),routes=records,
                        starts_per_route=n,horizon=length,offset_seed=args.offset_seed)
            if args.offset_seed is None:
                rms=np.stack([records[k]['rms_deg'] for k in DEV])
                slip=np.stack([records[k]['slip_m_s'] for k in DEV])
                diff=rms-rms[:,:1];change=slip-slip[:,:1]
                # These tolerances select a training candidate for separate full-route tests.
                violation=np.maximum.reduce([change[:,:,0].max(0)/.00035,change[DEV.index('left_turn'),:,1]/.006,
                                             diff[:,:,3].max(0)/.10,diff[:,:,1].max(0)/.12])
                feasible=(violation<=1)&(diff[:,:,0].mean(0)<0)
                eligible=np.flatnonzero(feasible)
                def rank(i):
                    return (diff[:,i,0].mean(),violation[i]) if len(eligible) else (violation[i],diff[:,i,0].mean())
                choice=min(eligible.tolist() if len(eligible) else list(range(1,len(gains))),key=rank)
                report.update(selected=choice,passed_training_constraints=bool(feasible[choice]),violation=violation.tolist())
            else:
                previous=json.loads((OUT/'heading-arms-r97/fit.json').read_text())
                assert previous['gains']==report['gains'] and previous['parent_sha']==report['parent_sha']
                choice=previous['selected'];report.update(selected=choice,training_sha=digest(OUT/'heading-arms-r97/fit.json'))
            atomic_json(d/'fit.json',report)
            print('selected',choice,gains[choice],[(k,round(r['rms_deg'][choice][0]-r['rms_deg'][0][0],3),
                  round(r['slip_m_s'][choice][0]-r['slip_m_s'][0][0],5)) for k,r in records.items()],flush=True)
            return

        probes=np.vstack((np.zeros(3),amp*np.eye(3),-amp*np.eye(3)))
        records={c.case_id:rollout(i,c,probes) for i,c in enumerate(sim.cases)}
        w=propose(records,amp)
        gains=np.stack((np.zeros(3),.25*w,.5*w,w,[.10,0,0],[0,.125,0],[0,0,.125]))
        out={}
        for i,c in enumerate(sim.cases):
            err,slip=rollout(i,c,gains)
            base_e,base_s=records[c.case_id]
            np.testing.assert_allclose(err[0],base_e[0],atol=1e-6);np.testing.assert_allclose(slip[0],base_s[0],atol=1e-8)
            out[c.case_id]=dict(yaw_rms_deg=np.sqrt((err**2).mean((1,2))).tolist(),slip_m_s=slip.tolist(),ticks=clip_data[c.case_id][0].tolist())
            print(c.case_id,'yaw',np.round(out[c.case_id]['yaw_rms_deg'][3],3),'slip delta',np.round(slip[3]-slip[0],5),flush=True)
        atomic_json(d/'fit.json',dict(parent_sha=digest(source/'25-policy.pt'),raw_sha=digest(raw),trials_per_route=n,horizon=length,
                    fitted=w.tolist(),gains=gains.tolist(),routes=out))
        print('waist / stance hip / swing hip',w,flush=True)
    finally:
        sim.workers.close()


if __name__=='__main__':
    main()

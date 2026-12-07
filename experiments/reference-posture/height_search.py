"""Optimize support-leg height feedback in matched batches of student-policy rollouts."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from contact_residual import physical_states
from foot_wrenches import instrument, measured
from pole_task import COURSE_ROOT
from pole_task.source_playback import load_course_bundle
from pole_task.source_runtime import source_nominal_context
from ppo import ParallelCourse
from refine import NaturalActor
from screen import OUT, DEV, atomic_json, digest
from support_height import support_features


def height_action(h,g,raw,weights,gains,lower,upper):
    up=-h[:,-1,47:50]
    error=((g[:,:3]-.06*g[:,29:32])*up).sum(-1)
    left=(support_features(h)@weights).sigmoid()
    share=torch.stack((left,1-left),1)
    delta=(error-.004).clamp(0,.04)[:,None,None]*share[:,:,None]*gains[:,None,:]
    legs=raw[:,:12].reshape(-1,2,6).clone()
    ix=[0,3,4]
    legs[:,:,ix]=legs[:,:,ix]+2*delta.clamp(-.12,.12)
    return torch.cat((legs.flatten(1).clamp(lower[:12],upper[:12]),raw[:,12:]),1)


def starts(data,sim,*,source=None,offset=None):
    robot=data[0]
    scenarios=[]
    for clip,case in enumerate(sim.cases):
        trials=[(OUT/'waist-rate-r15/eval-10',0),(OUT/'slip-local-data-r19-653001/training-traces',0),
                (OUT/'waist-rate-r15/eval-10',87)] if source is None else [
                    (source,0),(offset,0),*((source,int((len(case.qpos)-98)*r)) for r in (.35,.9))]
        for directory,frame in trials:
            with np.load(directory/f'{case.case_id}.npz') as f:
                state=torch.from_numpy(f['state'][max(0,frame-9):frame+1])
                origin=f['state'][frame:frame+1]
            ctx=source_nominal_context(robot,torch.from_numpy(case.poles_xy)[None]).expand(len(state),-1)
            h=robot.observation(state,ctx)
            h=torch.cat([h[:1].expand(10-len(h),-1),h])
            scenarios.append((clip,frame,physical_states(origin)[0],state[-1,57:79].clone(),h))
    return scenarios


@torch.no_grad()
def evaluate(sim,actor,coefficients,support,scenarios,*,pose_feedback=False,action_fn=None):
    groups=len(coefficients);n=len(scenarios)
    for i,(clip,frame,state,previous,history) in enumerate(scenarios*groups):
        sim.clip[i],sim.frame[i],sim.state[i]=clip,frame,state
        sim.previous[i],sim.history[i]=previous,history
    gains=torch.tensor(np.repeat(coefficients,n,axis=0),dtype=torch.float32)
    metrics=[]
    for _ in range(96 if action_fn else 60 if pose_feedback else 32):
        _,goal,target,_=sim.inputs()
        h=sim.history
        if action_fn:
            a=action_fn(actor,h,goal,gains)
        elif pose_feedback:
            raw=actor(h,goal)
            from support_height import correct_support_pose
            legs=correct_support_pose(h,goal,raw[:,:12],support,gains,actor.base.lower,actor.base.upper)
            a=torch.cat((legs,raw[:,12:]),1)
        else:
            a=height_action(h,goal,actor(h,goal),support,gains,actor.base.lower,actor.base.upper)
        ctrl=np.repeat((sim.zero+sim.scale*a.numpy())[:,None],sim.decimation,axis=1)
        states,sensors=sim.workers.rollout([sim.models[i] for i in sim.clip],sim.buffers,sim.state,np.ascontiguousarray(ctrl))
        mask,speed=measured(sensors)
        sim.previous=a
        sim.state=states[:,-1].copy()
        sim.frame+=1
        actual,_,_,context=sim.inputs()
        obs=sim.robot.observation(actual,context)
        sim.history=torch.cat((h[:,1:],obs[:,None]),1)
        z=(actual[:,2]-target[:,2]).numpy()*100
        xy=(actual[:,:2]-target[:,:2]).norm(dim=1).numpy()*100
        leg=(actual[:,7:19]-target[:,7:19]).square().mean(-1).sqrt().numpy()*180/np.pi
        from pole_task.physics_student import observed_torso_roll, target_torso_roll, angle_delta
        from supermimic.robot import quat_apply,quat_inverse,normalize_quat
        desired=target_torso_roll(-h[:,-1,47:50],goal)
        observed=observed_torso_roll(obs)
        torso=angle_delta(observed,desired).numpy()*180/np.pi
        up=-obs[:,47:50]
        ref_up=quat_apply(quat_inverse(normalize_quat(goal[:,3:7])),-h[:,-1,47:50])
        pelvis=angle_delta(torch.atan2(up[:,1],up[:,2]),torch.atan2(ref_up[:,1],ref_up[:,2])).numpy()*180/np.pi
        metrics.append(np.stack((z,xy,leg,(mask*speed).sum((1,2)),mask.sum((1,2)),torso,pelvis,
                                 observed.numpy()*180/np.pi),1).reshape(groups,n,8))
    m=np.stack(metrics,axis=2)
    z=np.sqrt((m[:,:,:25,0]**2).mean(2))
    worst=np.maximum(-m[:,:,:25,0].min(2),0.)
    slip=m[:,:,:,3].sum(2)/m[:,:,:,4].sum(2).clip(1)
    xy=np.sqrt((m[:,:,:,1]**2).mean(2));legs=np.sqrt((m[:,:,:,2]**2).mean(2))
    opening=np.array([x[1]==0 for x in scenarios])
    result=dict(height=z[:,opening],worst=worst[:,opening],slip=slip,xy=xy,legs=legs,
                torso=np.sqrt((m[:,:,:,5]**2).mean(2)),pelvis=np.sqrt((m[:,:,:,6]**2).mean(2)))
    if action_fn:
        from scipy.signal import butter,sosfiltfilt
        fast=sosfiltfilt(butter(4,4.,fs=50,output='sos',btype='highpass'),m[:,:,:,5],axis=2)
        result['fast']=np.sqrt((fast[:,:,25:-25]**2).mean(2))
        head=sosfiltfilt(butter(4,4.,fs=50,output='sos',btype='highpass'),m[:,:,:,7],axis=2)
        result['head_fast']=np.sqrt((head[:,:,25:-25]**2).mean(2))
    return result


def main():
    out=OUT/'support-height-r22'
    out.mkdir(exist_ok=True)
    cfg=json.loads((COURSE_ROOT/'pole_task/config-scratch-b.json').read_text())
    cfg['evaluation_case_ids']=[]
    atomic_json(out/'train-config.json',cfg)
    data=load_course_bundle(out/'train-config.json',out/'refs',cache_dir=out/'cache')
    torch.set_num_threads(1)
    count=15
    sim=ParallelCourse(*data[:3],out,count*len(DEV)*3,5,'cpu',force_slip=True)
    sim.models=[instrument(out,c.case_id,m) for c,m in zip(sim.cases,sim.models)]
    sim.buffers=[mj.MjData(sim.models[0]) for _ in sim.buffers]
    actor=NaturalActor(data,True).eval()
    parent=OUT/'waist-rate-r15/10.pt'
    actor.load_head(torch.load(parent,weights_only=True))
    support=torch.from_numpy(np.load(OUT/'support-height-r21/support.npy')).float()
    scenarios=starts(data,sim)
    rng=np.random.default_rng(512074)
    center=np.zeros(3); records=[]
    try:
        for generation,radius in enumerate([3.,2.,1.2,.7]):
            directions=np.vstack((np.eye(3),rng.normal(size=(3,3))))
            directions/=np.linalg.norm(directions,axis=1)[:,None]
            coefficients=np.vstack((np.zeros(3),center,center+radius*directions,center-radius*directions,
                                    [.45*5,-5,.55*5])).clip(-9.,9.)
            m=evaluate(sim,actor,coefficients,support,scenarios)
            # Protect tracking and slip in all scenarios; the optimization target is startup height.
            score=m['height'].mean(1)+.4*m['worst'].mean(1)
            for key,allow,weight in [('legs',.12,1.1),('xy',.15,.8),('slip',.002,18.),('height',.08,1.)]:
                score+=np.maximum(m[key]-m[key][0]-allow,0.).mean(1)*weight
            for i,co in enumerate(coefficients):
                records.append(dict(generation=generation,gains=co.tolist(),score=float(score[i]),
                                    **{k:v[i].tolist() for k,v in m.items()}))
            win=int(np.argmin(score))
            center=coefficients[win]
            print(generation,center.round(3),'startup rms',m['height'][0].mean(),m['height'][win].mean(),flush=True)
            atomic_json(out/'search.json',dict(parent=digest(parent),scenarios=[(s[0],s[1]) for s in scenarios],
                                               draws=records,best_gains=center.tolist()))
    finally:
        sim.workers.close()


if __name__=='__main__':
    main()

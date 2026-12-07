"""Estimate the share of vertical support on the left foot from public pose history."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
from mujoco import rollout
import numpy as np
import torch
from scipy.special import expit

from contact_residual import physical_states
from foot_wrenches import WIDTH, SLOTS, instrument
from make_labels import prediction_model
from ppo import loaded_foot_model
from pole_task.source_environment import SourcePoleEnvironment
from pole_task.source_runtime import source_nominal_context
from screen import DEV, OUT, atomic_json, bundle


def support_features(history):
    frame=history[:,-1]
    mirror=frame.new_tensor([1,-1,-1,1,1,-1])
    def difference(x):
        return x[:,:6]-x[:,6:]*mirror
    def torque_proxy(f):
        return difference(.5*f[:,50:62]-f[:,:12])
    return torch.cat((difference(frame[:,:12]),.1*difference(frame[:,22:34]),
                      torque_proxy(frame),torque_proxy(history[:,-3]),frame[:,48:49],frame[:,44:45]/3),1)


def correct_support_pose(h,g,legs,support,gains,lower,upper):
    dz=((g[:,:3]-.06*g[:,29:32])*(-h[:,-1,47:50])).sum(-1)
    gate=((dz-.002)/.016).clamp(0,1)
    left=(support_features(h)@support).sigmoid()
    share=torch.stack((left,1-left),1)
    err=(2*g[:,7:19]-g[:,64:76]-h[:,-1,:12]).reshape(-1,2,6)
    delta=2*gate[:,None,None]*share[:,:,None]*err*gains.reshape(-1,1,6)
    return (legs+delta.clamp(-.18,.18).flatten(1)).clamp(lower[:12],upper[:12])


def fit(x,y):
    scale=x.std(0).clip(.03)
    x=x/scale
    w=np.zeros(x.shape[1])
    regularization=.003*np.eye(len(w))
    for _ in range(15):
        pred=expit(x@w)
        grad=x.T@(pred-y)/len(y)+regularization@w
        hessian=(x.T*(pred*(1-pred)))@x/len(y)+regularization
        w-=np.linalg.solve(hessian,grad)
    return w/scale


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('sources',nargs='+')
    args=p.parse_args()
    d=OUT/args.out;d.mkdir(exist_ok=True)
    robot,_,cases,_=bundle(d)
    rows={}
    with TemporaryDirectory(dir=d) as tmp:
        for name in DEV:
            case=cases[name]; assert case.split in ('train','retention')
            env=SourcePoleEnvironment(case,Path(tmp)/f'{name}.xml',robot,seed=1);env.reset(0)
            model=instrument(Path(tmp),name,loaded_foot_model(env,Path(tmp),prediction_model(env,Path(tmp))))
            x,y=[],[]
            for source in args.sources:
                with np.load(OUT/source/f'{name}.npz') as f:
                    states=torch.from_numpy(f['state'][:-1])
                    cmd=env.zero+env.action_scale*f['actions']
                n=len(cmd);ctx=source_nominal_context(robot,torch.from_numpy(case.poles_xy)[None]).expand(n,-1)
                obs=robot.observation(states,ctx)
                h=obs[(torch.arange(n)[:,None]+torch.arange(-9,1)).clamp_min(0)]
                _,s=rollout.rollout(model,mj.MjData(model),physical_states(states.numpy()),
                                    np.repeat(cmd[:,None],env.decimation,axis=1))
                forces=s[:,:,-32-WIDTH:-32].reshape(n,env.decimation,2,SLOTS,7)[...,1].clip(0).sum(-1).mean(1)
                total=forces.sum(-1); mask=total>10
                x.append(support_features(h).numpy()[mask]);y.append(forces[mask,0]/total[mask])
            rows[name]=(np.concatenate(x),np.concatenate(y))
    cv={}
    for k,(x,y) in rows.items():
        data=[v for n,v in rows.items() if n!=k]
        w=fit(*map(np.concatenate,zip(*data)))
        pred=expit(x@w)
        confident=(y>.75)|(y<.25)
        cv[k]=dict(mean_absolute_error=float(np.abs(pred-y).mean()),equal_share_error=float(np.abs(.5-y).mean()),
                   dominant_foot_accuracy=float(((pred[confident]>.5)==(y[confident]>.5)).mean()),
                   confident_samples=int(confident.sum()),samples=len(y))
    w=fit(*map(np.concatenate,zip(*rows.values())))
    np.save(d/'support.npy',w)
    atomic_json(d/'support-fit.json',dict(sources=args.sources,leave_one_route_out=cv))
    print(cv)

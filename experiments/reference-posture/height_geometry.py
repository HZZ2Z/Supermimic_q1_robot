"""Decompose pelvis-height differences at the same frame using a fixed measured support share."""
import argparse
import itertools
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
from mujoco import rollout
import numpy as np

from contact_residual import physical_states
from foot_wrenches import WIDTH, SLOTS, instrument
from make_labels import prediction_model
from ppo import loaded_foot_model
from pole_task.source_environment import SourcePoleEnvironment
from screen import OUT, DEV, bundle, atomic_json


def analyze(directory,name,data,tmp,joints=False):
    robot,_,cases,_=data
    env=SourcePoleEnvironment(cases[name],tmp/f'{name}.xml',robot,seed=0)
    env.reset(0)
    model=instrument(tmp,name,loaded_foot_model(env,tmp,prediction_model(env,tmp)))
    with np.load(directory/f'{name}.npz') as f:
        states=f['state'][:27];ref=f['ref'][:27];commands=f['actions'][:26]
    control=np.repeat((env.zero+env.action_scale*commands)[:,None],env.decimation,axis=1)
    _,sensors=rollout.rollout(model,mj.MjData(model),physical_states(states[:-1]),control)
    force=sensors[:,:,-32-WIDTH:-32].reshape(len(control),env.decimation,2,SLOTS,7)[...,1].clip(0).sum(-1)
    foot_geoms=([g for g,side in env._foot_by_geom.items() if side==i and
                 (model.geom_contype[g] or model.geom_conaffinity[g])] for i in range(2))
    foot_geoms=list(foot_geoms)
    floor=model.geom('floor').id
    temp=mj.MjData(model)
    def clearance(pose):
        temp.qpos[:]=pose
        mj.mj_fwdPosition(model,temp)
        return 100*np.array([min(mj.mj_geomDistance(model,temp,floor,g,1.,None) for g in foot) for foot in foot_geoms])
    groups={'pelvis_orientation':np.arange(3,7),'hips':[7,8,9,13,14,15],
            'knees':[10,16],'ankles':[11,12,17,18]}
    if joints:
        groups={'pelvis_orientation':np.arange(3,7),'hip_pitch':[7,13],'hip_roll':[8,14],
                'hip_yaw':[9,15],'knee':[10,16],'ankle_pitch':[11,17],'ankle_roll':[12,18]}
    deficit=100*(ref[:26,2]-states[:26,2])
    frames=[]
    for i in ([int(np.argmax(deficit))] if joints else range(1,26)):
        # The final measured load from the preceding step is nearest to the recorded pose.
        loads=force[i-1,-1]
        if loads.sum()<=10:
            continue
        share=loads/loads.sum()
        actual,r=states[i,:29],ref[i]
        ref_clear=clearance(r); actual_clear=clearance(actual)
        effects={}
        for mask in itertools.product((0,1),repeat=len(groups)):
            pose=r.copy()
            for j,ids in enumerate(groups.values()):
                if mask[j]:pose[ids]=actual[ids]
            effects[mask]=float(share@clearance(pose))
        parts={}
        n=len(groups)
        for j,g in enumerate(groups):
            value=0.
            for mask,a in effects.items():
                if mask[j]:continue
                b=list(mask);b[j]=1
                k=sum(mask)
                value+=math.factorial(k)*math.factorial(n-1-k)/math.factorial(n)*(effects[tuple(b)]-a)
            parts[g]=value
        floor_gap=float(share@(ref_clear-actual_clear))
        # Swapping joint and orientation geometry while holding root translation fixed is additive here.
        np.testing.assert_allclose(deficit[i],floor_gap+sum(parts.values()),atol=2.e-4)
        frames.append(dict(frame=i,time_s=.02*i,deficit_cm=float(deficit[i]),support_share=share.tolist(),
                           ref_sole_clearance_cm=ref_clear.tolist(),actual_sole_clearance_cm=actual_clear.tolist(),
                           floor_gap_cm=floor_gap,configuration_cm=parts))
    worst=max(frames,key=lambda row:row['deficit_cm'])
    return dict(worst_loaded=worst,loaded_frames=frames,raw_worst_cm=float(deficit.max()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('evaluation');p.add_argument('--joints',action='store_true');a=p.parse_args()
    d=OUT/a.evaluation
    data=bundle(OUT/'slip-speed-comparisons')
    with TemporaryDirectory() as tmp:
        results={k:analyze(d,k,data,Path(tmp),a.joints) for k in DEV}
    atomic_json(d/('height-geometry-joints.json' if a.joints else 'height-geometry.json'),results)
    for k,v in results.items():
        w=v['worst_loaded']
        print(k,w['time_s'],round(w['deficit_cm'],2),round(w['floor_gap_cm'],2),
              {n:round(x,2) for n,x in w['configuration_cm'].items()},np.round(w['support_share'],2))

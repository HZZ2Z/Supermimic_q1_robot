"""Measure step width and centre of mass in a common course heading."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
from mujoco import rollout
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from contact_residual import physical_states,touchdown_events
from foot_wrenches import instrument,measured
from make_labels import prediction_model
from pole_task.source_environment import SourcePoleEnvironment
from ppo import loaded_foot_model
from screen import OUT,atomic_json,bundle


def analyze(data,directory,name,tmp):
    robot,_,cases,_=data
    case=cases[name]
    env=SourcePoleEnvironment(case,tmp/f'{name}.xml',robot,seed=1);env.reset(0)
    model=instrument(tmp,name,loaded_foot_model(env,tmp,prediction_model(env,tmp)))
    buf=mj.MjData(model)
    feet=[model.body(k+'_ankle_roll_link').id for k in ('left','right')]
    pelvis=model.body('pelvis').id
    with np.load(directory/f'{name}.npz') as f:
        q=f['state'][:-1];cmd=f['actions'];ref=f['ref'][:len(q)]
    yaw=gaussian_filter1d(np.unwrap(Rotation.from_quat(ref[:,3:7],scalar_first=True).as_euler('ZYX')[:,0]),20)
    lat=np.stack((-np.sin(yaw),np.cos(yaw)),1)
    _,sense=rollout.rollout(model,buf,physical_states(q),np.repeat((env.zero+env.action_scale*cmd)[:,None],env.decimation,axis=1))
    mask,_,normal=measured(sense,with_load=True)
    load=normal.mean(1);foot=load.argmax(1)
    single=np.flatnonzero((np.arange(len(q))>=25)&(load.sum(1)>10)&(load.max(1)>.85*load.sum(1)))
    step=[s//env.decimation for s,_ in touchdown_events(mask.reshape(-1,2)) if s//env.decimation>=25]
    assert len(step)>0 and len(single)>0
    def stats(poses):
        points=[]
        for t,pose in enumerate(poses):
            buf.qpos[:]=pose[:29];mj.mj_kinematics(model,buf);mj.mj_comPos(model,buf)
            xy=np.vstack((buf.xpos[feet,:2],buf.subtree_com[pelvis,:2]))
            points.append(100*(xy-pose[:2])@lat[t])
        xy=np.stack(points);width=xy[:,0]-xy[:,1];side=foot[single]
        inward=(xy[single,side]-xy[single,2])*(1-2*side)
        return dict(touchdown_spacing_cm=float(width[step].mean()),single_support_spacing_cm=float(width[single].mean()),
                    com_inward_cm=float(inward.mean()))
    return dict(landings=len(step),single_support_frames=len(single),actual=stats(q),reference_geometry_same_frames=stats(ref))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('evaluations',nargs='+');args=p.parse_args()
    data=bundle(OUT/'support-height-r21')
    with TemporaryDirectory() as tmp:
        for evaluation in args.evaluations:
            d=OUT/evaluation
            report={k:analyze(data,d,k,Path(tmp)) for k in ('straight','nominal-01','left_turn')}
            atomic_json(d/'stance-geometry.json',report)
            print(evaluation,[(k,round(v['actual']['touchdown_spacing_cm'],2)) for k,v in report.items()],flush=True)

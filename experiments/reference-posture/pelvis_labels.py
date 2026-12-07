"""Find coronal hip/ankle corrections in paired short physical rollouts."""
import argparse
from tempfile import TemporaryDirectory
from pathlib import Path

import mujoco as mj
from mujoco import rollout
import numpy as np
import torch

from contact_residual import physical_states
from foot_wrenches import instrument, measured
from gait import pelvis_roll
from make_labels import prediction_model
from pole_task.physics_student import torso_roll_from_up
from pole_task.source_environment import SourcePoleEnvironment
from ppo import loaded_foot_model
from screen import DEV, OUT, atomic_json, bundle, digest
from supermimic.robot import normalize_quat, quat_apply, quat_inverse


def angles(poses):
    q = torch.from_numpy(poses)
    orientation = normalize_quat(q[...,3:7])
    vertical = torch.zeros_like(q[...,:3])
    vertical[...,2] = 1.
    up = quat_apply(quat_inverse(orientation), vertical)
    torso = torso_roll_from_up(up, q[...,19], q[...,20])
    return torch.stack([pelvis_roll(orientation),torso], -1).rad2deg().numpy()


def collect(source, dest):
    torch.set_num_threads(1)
    src, out = OUT/source, OUT/dest
    out.mkdir(exist_ok=True)
    robot, _, cases, _ = bundle(out)
    # The first branch always reproduces the unmodified action sequence.
    directions = [np.zeros(12)]
    for foot in (0,1):
        for direction in np.arange(8)*np.pi/4:
            v = np.zeros(12)
            v[[foot*6+1,foot*6+5]] = [np.cos(direction),np.sin(direction)]
            directions.extend([.05*v, .10*v])
    directions = np.asarray(directions)
    envelope = np.r_[.5,1.,1.,.65,.3,np.zeros(7)]
    report = {}
    with TemporaryDirectory(dir=out) as scratch, rollout.Rollout(nthread=4) as workers:
        tmp = Path(scratch)
        for name in DEV:
            case = cases[name]
            assert case.split in ('train','retention')
            env = SourcePoleEnvironment(case,tmp/f'{name}.xml',robot,seed=1)
            env.reset(0)
            model = instrument(tmp,name,loaded_foot_model(env,tmp,prediction_model(env,tmp)))
            buffers = [mj.MjData(model) for _ in range(4)]
            path = src/f'{name}.npz'
            with np.load(path) as trace:
                ctrl = env.zero + env.action_scale*trace['actions']
                physical = physical_states(trace['state'])
                ref = angles(trace['ref'])
                recorded = angles(trace['state'][:,:29])
            events, baseline_drift = [], []
            for tick in range(25,len(ctrl)-11,5):
                control = np.broadcast_to(ctrl[tick:tick+12], (len(directions),12,ctrl.shape[1])).copy()
                control[:,:,:12] += env.action_scale*envelope[None,:,None]*directions[:,None]
                control = control.clip(model.jnt_range[1:,0],model.jnt_range[1:,1])
                states,sensors = workers.rollout(model,buffers,physical[tick:tick+1],np.repeat(control,10,axis=1))
                poses = states[:,9::10,1:30]
                observed = angles(poses)
                desired = ref[tick+1:tick+13]
                error = (observed-desired+180)%360-180
                pelvis,torso = np.sqrt((error[:,2:]**2).mean(1)).T
                speed = np.sqrt((np.diff(error[:,:,0],axis=1)**2).mean(1))/.02
                load,slip = measured(sensors)
                distance = (load*slip).sum((1,2))*model.opt.timestep
                duration = load.sum(1)*model.opt.timestep
                position = np.linalg.norm(poses[:,-1,:2]-poses[0,-1,:2],axis=1)
                height = abs(poses[:,-1,2]-poses[0,-1,2])
                viable = ((distance<=distance[0]+.0008) & (position<=.003) & (height<=.002)
                          & (torso<=torso[0]+.15) & (speed<=speed[0]+3)
                          & (abs(duration-duration[0]).max(1)<=.012))
                cost = pelvis + .20*torso + .008*speed + .4*np.linalg.norm(directions,axis=1)
                win = int(np.where(viable,cost,np.inf).argmin())
                assert viable[0] and viable[win] and cost[win]<=cost[0]
                if pelvis[win] > pelvis[0]-.08:
                    win = 0
                foot = int(np.any(directions[win,6:]))
                events.append(dict(begin=tick,foot=foot,correction=directions[win,6*foot:6*foot+6].tolist(),
                                   before=float(pelvis[0]),after=float(pelvis[win]),
                                   slide_before_m=float(distance[0]),slide_after_m=float(distance[win])))
                baseline_drift.append(float(np.max(abs(observed[0,:,0]-recorded[tick+1:tick+13,0]))))
            report[name] = dict(replay_sha256=digest(path),events=events,
                                median_control_replay_drift_deg=float(np.median(baseline_drift)),
                                max_control_replay_drift_deg=max(baseline_drift))
            atomic_json(out/'events.json', report)
            print(name,len(events),sum(e['after']<e['before'] for e in events),
                  round(np.mean([e['before']-e['after'] for e in events]),3),
                  round(np.median(baseline_drift),3),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('destination')
    args=p.parse_args()
    collect(args.source,args.destination)

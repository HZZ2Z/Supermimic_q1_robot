"""Calibrate small pre-landing leg corrections on the four public training motions."""
import argparse
from tempfile import TemporaryDirectory
from pathlib import Path

import mujoco as mj
from mujoco import rollout
import numpy as np
from scipy.spatial.transform import Rotation

from make_labels import prediction_model
from ppo import loaded_foot_model
from pole_task.source_environment import SourcePoleEnvironment
from foot_wrenches import instrument, measured
from screen import DEV, OUT, atomic_json, bundle, digest


def physical_states(states):
    velocity=states[:,29:57].copy()
    velocity[:,3:6]=Rotation.from_quat(states[:,3:7],scalar_first=True).inv().apply(velocity[:,3:6])
    return np.column_stack((np.zeros(len(velocity)),states[:,:29],velocity))


def touchdown_events(loading):
    events=[]
    for foot in (0,1):
        gaps=0
        last=-100
        for step,loaded in enumerate(loading[:,foot]):
            if loaded and gaps>10 and step-last>=50 and 50<=step<len(loading)-90:
                events.append((step,foot))
                last=step
            gaps=0 if loaded else gaps+1
    return sorted(events)


def phase_distance(load, speed, foot, dt, phase_name):
    from pole_task.foot_contact import foot_slip_phase_metrics
    distance, duration = [], []
    for mask, velocity in zip(load, speed):
        samples = np.zeros((*mask.shape, 4))
        samples[:,foot,0] = mask[:,foot]
        samples[:,foot,1] = mask[:,foot]*velocity[:,foot]
        # The objective uses only the force-weighted first moment and loaded time.
        phase = foot_slip_phase_metrics(samples, dt)[phase_name]
        time = sum(phase['contact_time_s'])
        duration.append(time)
        distance.append((phase['slip_mean_m_s'] or 0.) * time)
    return np.array(distance), np.array(duration)


def collect(data,src,out,phase='touchdown'):
    robot,_,cases,_=data
    base_directions=np.vstack([np.zeros((1,6)),np.eye(6),-np.eye(6)])
    report={}
    with TemporaryDirectory(dir=out) as tmp, rollout.Rollout(nthread=4) as workers:
        directory=Path(tmp)
        for k in DEV:
            case=cases[k]
            assert case.split in ('train','retention')
            env=SourcePoleEnvironment(case,directory/f'{k}.xml',robot,seed=1)
            env.reset(0)
            model=instrument(directory,k,loaded_foot_model(env,directory,prediction_model(env,directory)))
            buffers=[mj.MjData(model) for _ in range(4)]
            with np.load(src/f'{k}.npz') as f:
                actions=f['actions']
                physical=physical_states(f['state'])
            ctrl=env.zero+env.action_scale*actions
            _,sense=workers.rollout(model,buffers,physical[:-1],np.repeat(ctrl[:,None],10,axis=1))
            loaded=measured(sense)[0].reshape(-1,2)
            if phase=='liftoff':
                starts=sorted((len(loaded)-1-i,foot) for i,foot in touchdown_events(loaded[::-1]))
                starts=[(i,foot) for i,foot in starts if i//10>=4 and i//10+8<=len(ctrl)]
            else:
                starts=touchdown_events(loaded)
            records=[]
            for substep,foot in starts:
                tick=substep//10
                begin=tick-4
                nominal=ctrl[begin:begin+12]
                envelope=np.array([.5,1.,1.,.65,.30,0,0,0,0,0,0,0])
                leg=slice(6*foot,6*foot+6)

                def evaluate(directions):
                    target=np.broadcast_to(nominal,(len(directions),12,22)).copy()
                    target[:,:,leg]+=env.action_scale*envelope[None,:,None]*directions[:,None]
                    target=target.clip(model.jnt_range[1:,0],model.jnt_range[1:,1])
                    states,sensors=workers.rollout(model,buffers,physical[begin:begin+1],
                                                   np.repeat(target,10,axis=1))
                    load,speed=measured(sensors)
                    dt=model.opt.timestep
                    distance=(load*speed).sum(axis=1)*dt
                    # Compare equal-length foot-time and penalize avoiding load or leaving balance to a later step.
                    duration=load.sum(axis=1)*dt
                    end=states[:,-1,1:]
                    root=np.linalg.norm(end[:,:3]-end[0,:3],axis=1)
                    rotation=2*np.linalg.norm(end[:,3:7]-end[0,3:7],axis=1)
                    v=np.linalg.norm(end[:,29:32]-end[0,29:32],axis=1)
                    score=(distance[:,foot]+.5*distance[:,1-foot]+.15*np.abs(duration-duration[0]).sum(1)
                           +1.2*root+.06*rotation+.015*v+.008*np.linalg.norm(directions,axis=1))
                    if phase in ('liftoff', 'touchdown-weighted'):
                        name = 'touchdown' if phase == 'touchdown-weighted' else 'liftoff'
                        dist, time = phase_distance(load, speed, foot, dt, name)
                        score += 2*dist + 2*np.abs(time-time[0])
                        if phase == 'touchdown-weighted':
                            # Preserve contact and exclude probes that increase landing speed.
                            feasible = (time[0] > 0) & (time > 0) & (dist*time[0] <= dist[0]*time + 1e-12)
                            feasible[0] = True
                            score[~feasible] = np.inf
                    else:
                        dist = distance[:,foot]
                        time = duration[:,foot]
                    return score, distance, root, dist, time

                probe=.08*base_directions
                cost,*_=evaluate(probe)
                if phase == 'touchdown-weighted':
                    # Infeasible probes offer no measured improvement over the baseline.
                    cost = np.minimum(cost, cost[0])
                descent=(cost[7:]-cost[1:7])
                descent/=max(np.linalg.norm(descent),1.e-8)
                coords=np.vstack([probe,.06*descent,.12*descent,.16*descent,1.5*probe[cost.argmin()]])
                score,distance,root,dist,time=evaluate(coords)
                winner=score.argmin()
                if phase == 'touchdown-weighted' and winner:
                    assert time[winner] > 0 and dist[winner]*time[0] <= dist[0]*time[winner]+1e-12
                records.append(dict(foot=foot,substep=substep,begin=begin,correction=coords[winner].tolist(),
                                    before=float(distance[0,foot]),after=float(distance[winner,foot]),
                                    score_before=float(score[0]),score_after=float(score[winner]),root_change_m=float(root[winner]),
                                    target_distance_before=float(dist[0]),target_distance_after=float(dist[winner]),
                                    target_time_before=float(time[0]),target_time_after=float(time[winner])))
            assert records and all(r['score_after']<=r['score_before'] for r in records)
            report[k]=dict(replay_sha256=digest(src/f'{k}.npz'),phase=phase,events=records)
            atomic_json(out/'events.json',report)
            print(k,len(records),sum(r['score_after']<r['score_before'] for r in records),
                  np.round([sum(r[key] for r in records) for key in ('before','after')],3),flush=True)


def offset_traces(data,head,seed,directory):
    import torch
    from refine import NaturalActor
    from start_offset import OffsetEnvironment, draw_offsets
    from pole_task.source_runtime import run_source_episode
    robot,motions,cases,_=data
    actor=NaturalActor(data,True).eval()
    actor.load_head(torch.load(head,weights_only=True))
    torch.set_num_threads(1)
    directory.mkdir(exist_ok=True)
    metadata={}
    for i,k in enumerate(DEV):
        case=cases[k]
        clip=next(j for j,c in enumerate(motions.cases) if c.identity==case.identity)
        xy,yaw=draw_offsets(np.random.default_rng(seed+i),1)
        xml=directory/f'{k}.xml'
        env=OffsetEnvironment(case,xml,robot,seed=seed+i,offset_xy=xy[0],yaw_deg=yaw[0])
        ep=run_source_episode(actor,robot,motions,case,clip,xml,start_frame=0,seed=seed+i,environment=env)
        np.savez_compressed(directory/f'{k}.npz',state=ep.states,actions=ep.actions,ref=case.qpos)
        metadata[k]=dict(seed=seed+i,xy=xy[0].tolist(),yaw=float(yaw[0]),steps=ep.steps,completed=ep.result['route_success'])
    atomic_json(directory/'origins.json',dict(head_sha256=digest(head),routes=metadata))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('dest');p.add_argument('--head',type=Path)
    p.add_argument('--offset-seed',type=int);p.add_argument('--phase',choices=['touchdown','liftoff','touchdown-weighted'],default='touchdown');a=p.parse_args()
    out=OUT/a.dest;out.mkdir(exist_ok=True)
    data=bundle(out);src=OUT/a.source
    if a.offset_seed is not None:
        if a.head is None: p.error('offset traces need --head')
        src=out/'training-traces'
        offset_traces(data,a.head,a.offset_seed,src)
    collect(data,src,out,phase=a.phase)

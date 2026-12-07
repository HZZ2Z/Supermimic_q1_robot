"""Measure closed-loop responses to a hip/ankle pitch pulse before the landing foot loads."""
import argparse
import json

import mujoco as mj
import numpy as np
import torch

from contact_residual import phase_distance,physical_states,touchdown_events
from fit_contact_head import policy_inputs
from foot_wrenches import instrument,measured
from pole_task import COURSE_ROOT
from pole_task.source_playback import load_course_bundle
from ppo import ParallelCourse
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,digest
from start_offset import OffsetEnvironment,draw_offsets
from pole_task.source_runtime import run_source_episode


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--offset-seed',type=int)
    parser.add_argument('--reference-brake',action='store_true')
    parser.add_argument('--observed-brake',action='store_true',help='Use public observed foot motion in the same IK solve')
    parser.add_argument('--relative-clearance',action='store_true',help='Lift the reference swing sole relative to the slower opposite sole')
    args=parser.parse_args()
    if args.observed_brake and not args.reference_brake:
        parser.error('Observed motion uses the reference-brake comparison settings')
    if args.relative_clearance and (not args.reference_brake or args.observed_brake):
        parser.error('Clearance uses the reference geometry and the same probe settings')
    torch.set_num_threads(1)
    name='reference-brake-r80' if args.reference_brake else 'landing-pulse-r74'
    if args.observed_brake:name='observed-brake-r83'
    if args.relative_clearance:name='relative-clearance-r87'
    if args.offset_seed is not None:name+=f'-{args.offset_seed}'
    d=OUT/name;d.mkdir(exist_ok=True)
    cfg=json.loads((COURSE_ROOT/'pole_task/config-scratch-b.json').read_text())
    cfg['evaluation_case_ids']=[]
    atomic_json(d/'train-config.json',cfg)
    data=load_course_bundle(d/'train-config.json',d/'refs',cache_dir=d/'cache')
    assert set(data[2])==set(DEV)
    parent=OUT/'waist-response-r64/150.pt'
    actor=NaturalActor(data,True).eval();actor.load_head(torch.load(parent,weights_only=True))
    if args.observed_brake:
        from public_brake import ObservedBrake
        observed_brake=ObservedBrake(data[0]).eval()
    policy=OUT/'waist-validated-r65/policy.pt'
    exported=torch.jit.load(str(policy)).eval() if args.offset_seed is not None and not args.reference_brake else None
    amplitudes=[0.,.25,-.25,.5,-.5,1.,-1.] if args.reference_brake else [0.,.015,-.015,.03,-.03,.06,-.06]
    batch=8
    sim=ParallelCourse(*data[:3],d,batch*len(amplitudes),4,'cpu',force_slip=True)
    sim.models=[instrument(d,c.case_id,m) for c,m in zip(sim.cases,sim.models)]
    sim.buffers=[mj.MjData(sim.models[0]) for _ in sim.buffers]
    idx=torch.arange(sim.count)
    amp=torch.tensor(amplitudes).repeat_interleave(batch)
    report=dict(parent_sha=digest(parent),export_sha=digest(policy),offset_seed=args.offset_seed,amplitudes=amplitudes,routes={})
    try:
        for ci,case in enumerate(sim.cases):
            name=case.case_id
            replay=OUT/'waist-validated-r65/five'/f'{name}.npz'
            if args.reference_brake:
                if not args.observed_brake:
                    from reference_brake import brake_direction
                    direction,effect=brake_direction(sim.models[ci],case.qpos,sim.dt*sim.decimation,sim.scale,args.relative_clearance)
                    direction=torch.from_numpy(direction).float()
                donor='landing-pulse-r74' if args.offset_seed is None else f'landing-pulse-r74-{args.offset_seed}'
                previous=json.loads((OUT/donor/'response.json').read_text())
                if args.offset_seed is not None:
                    assert previous['export_sha']==digest(policy)
                    replay=OUT/donor/f'{name}.npz'
                assert digest(replay)==previous['routes'][name]['source_sha']
            if exported is not None:
                seed=args.offset_seed+ci
                xy,yaw=draw_offsets(np.random.default_rng(seed),1)
                xml=d/f'offset-{name}.xml'
                env=OffsetEnvironment(case,xml,data[0],seed=seed,offset_xy=xy[0],yaw_deg=yaw[0])
                clip=next(i for i,c in enumerate(data[1].cases) if c.identity==case.identity)
                episode=run_source_episode(exported,*data[:2],case,clip,xml,start_frame=0,seed=seed,environment=env)
                replay=d/f'{name}.npz'
                np.savez_compressed(replay,state=episode.states,actions=episode.actions,completed=episode.result['route_success'])
            with np.load(replay) as f:
                states=torch.from_numpy(f['state'])
                actions=f['actions']
            physical=physical_states(states.numpy())
            ctrl=np.repeat((sim.zero+sim.scale*actions)[:,None],sim.decimation,axis=1)
            _,sensors=sim.workers.rollout(sim.models[ci],sim.buffers,physical[:-1],ctrl)
            events=touchdown_events(measured(sensors)[0].reshape(-1,2))
            # After registration expires the parent implements the deployed policy exactly.
            starts=[(t//sim.decimation-4,foot) for t,foot in events if t//sim.decimation>=54 and t//sim.decimation+8<len(actions)]
            assert starts
            history,recorded_goals=policy_inputs(data,case,states)
            rows=[]
            for offset in range(0,len(starts),batch):
                part=starts[offset:offset+batch]
                ticks,feet=np.array(part+[part[-1]]*(batch-len(part))).T
                ix=np.tile(ticks,len(amplitudes))
                previous_goal=recorded_goals[ix-1]
                foot=torch.as_tensor(np.tile(feet,len(amplitudes)))
                sim.clip[:]=ci;sim.frame[:]=ix
                sim.state=physical[ix].copy();sim.previous=states[ix,57:79].clone()
                sim.history=history[ix].clone()
                samples=[]
                for j in range(12):
                    _,g,_,_=sim.inputs()
                    act=actor(sim.history,g)
                    if j==0:
                        torch.testing.assert_close(act[:batch],torch.from_numpy(actions[ticks]),atol=3e-4,rtol=1e-4)
                    if j<4:
                        delta=amp*(.5,1.,1.,.5)[j]
                        hip=6*foot
                        if args.reference_brake:
                            joints=hip[:,None]+torch.tensor([0,3,4])
                            if args.observed_brake:
                                step_direction=observed_brake(sim.history,g,previous_goal)[idx,foot]
                            else:
                                step_direction=direction[ix+j,foot][:,[0,3,4]]
                            change=delta[:,None]*step_direction
                            act[idx[:,None],joints]=(act[idx[:,None],joints]+change).clamp(actor.base.lower[joints],actor.base.upper[joints])
                        else:
                            ankle=hip+4
                            act[idx,hip]=(act[idx,hip]+delta).clamp(actor.base.lower[hip],actor.base.upper[hip])
                            act[idx,ankle]=(act[idx,ankle]-delta).clamp(actor.base.lower[ankle],actor.base.upper[ankle])
                    ctrl=np.repeat((sim.zero+sim.scale*act.numpy())[:,None],sim.decimation,axis=1)
                    trajectory,sensors=sim.workers.rollout(sim.models[ci],sim.buffers,sim.state,ctrl)
                    samples.append(measured(sensors))
                    sim.state=trajectory[:,-1].copy();sim.previous=act;sim.frame+=1
                    previous_goal=g
                    new,_,_,ctx=sim.inputs()
                    sim.history=torch.cat((sim.history[:,1:],sim.robot.observation(new,ctx)[:,None]),1)
                load,speed=[np.concatenate(x,axis=1) for x in zip(*samples)]
                glob_dist=(load*speed).sum((1,2))*sim.dt
                glob_time=load.sum((1,2))*sim.dt
                for n,(tick,leg) in enumerate(part):
                    k=np.arange(n,sim.count,batch)
                    dist,time=phase_distance(load[k],speed[k],leg,sim.dt,'touchdown')
                    drift=np.linalg.norm(sim.state[k,1:4]-sim.state[k[0],1:4],axis=1)
                    rows.append(dict(frame=int(tick),foot=int(leg),distance=dist.tolist(),time=time.tolist(),
                                     all_distance=glob_dist[k].tolist(),all_time=glob_time[k].tolist(),root_delta_m=drift.tolist()))
            report['routes'][name]=dict(source_sha=digest(replay),events=rows)
            if args.reference_brake:
                if not args.observed_brake:
                    phases=np.array([effect[t:t+4,f] for t,f in starts]).reshape(-1,4)
                    key='clearance_requested_achieved_forward_pitch_rms' if args.relative_clearance else 'linearized_rms'
                    report['routes'][name][key]=np.sqrt(np.mean(phases**2,axis=0)).tolist()
                neutral=lambda records:np.array([[r['distance'][0],r['time'][0],r['all_distance'][0],r['all_time'][0]] for r in records])
                np.testing.assert_allclose(neutral(rows),neutral(previous['routes'][name]['events']),atol=1e-10,rtol=1e-7)
            atomic_json(d/'response.json',report)
            totals=np.array([r['distance'] for r in rows]).sum(0)/np.array([r['time'] for r in rows]).sum(0)
            print(name,len(rows),np.round(totals,4),flush=True)
    finally:
        sim.workers.close()


if __name__=='__main__':
    main()

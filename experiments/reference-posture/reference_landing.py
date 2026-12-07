"""Compare the same shoe point and the same 20 ms interval in physics and reference."""
import argparse

import mujoco as mj
import numpy as np
import torch

from landing_velocity import LandingTrace,analyze_contacts
from pole_task.source_runtime import run_source_episode
from screen import OUT,atomic_json,bundle,digest
from start_offset import OffsetEnvironment,draw_offsets


class LandingOffset(OffsetEnvironment,LandingTrace):
    pass


def point_path(model,poses,body,local):
    data=mj.MjData(model)
    path=[]
    for q in poses:
        data.qpos[:]=q
        mj.mj_kinematics(model,data)
        path.append(data.xpos[body]+data.xmat[body].reshape(3,3)@local)
    return np.array(path)


def advance(path,end,length,shift):
    at=end+shift
    return (np.array([np.interp(at,np.arange(len(path)),v)-np.interp(at-length,np.arange(len(path)),v)
                      for v in path.T]))/(length*.02)


@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('name',choices=('straight','nominal-01','left_turn','right_turn'))
    p.add_argument('--first',type=int,required=True);p.add_argument('--count',type=int,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    d=OUT/'reference-landing-r79';d.mkdir(exist_ok=True)
    robot,motions,cases,_=bundle(d);case=cases[args.name]
    clip=next(i for i,c in enumerate(motions.cases) if c.identity==case.identity)
    src=OUT/'waist-validated-r65/policy.pt';actor=torch.jit.load(str(src)).eval()
    report=dict(policy=digest(src),case=args.name,window_s=.02,seeds={})
    for seed in range(args.first,args.first+args.count):
        xy,yaw=draw_offsets(np.random.default_rng(seed),1);xml=d/f'{args.name}.xml'
        env=LandingOffset(case,xml,robot,seed=seed,offset_xy=xy[0],yaw_deg=yaw[0])
        ep=run_source_episode(actor,robot,motions,case,clip,xml,start_frame=0,seed=seed,environment=env)
        events=analyze_contacts(env,case.qpos)['events'];out=[]
        for e in events:
            t=round(e['t']/env.model.opt.timestep);frame=t/env.decimation
            if frame<5 or frame+4>=ep.steps:continue
            foot=e['foot'];body=env.bodies[foot]
            local=env.samples[t][foot][3]
            # Only the nearby keyframes are needed for the equal-bandwidth comparison.
            lo=int(frame)-5;hi=int(frame)+6
            ref=point_path(env.model,case.qpos[lo:hi],body,local)
            actual=point_path(env.model,ep.states[lo:hi,:29],body,local)
            at=frame-lo
            w,x,y,z=case.qpos[int(frame),3:7]
            heading=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
            forward=np.array([np.cos(heading),np.sin(heading)])
            val=lambda path,shift:float(advance(path,at,1.,shift)[:2]@forward)
            # The physical velocity integral and 50 Hz finite difference may differ around impact.
            physical=[]
            for i in range(t-env.decimation,t):
                rot,linear,angular,_=env.samples[i][foot]
                physical.append((linear+np.cross(angular,rot@local))[:2]@forward)
            out.append(dict(foot=foot,frame=frame,actual_forward_m_s=val(actual,0),
                            actual_substep_forward_m_s=float(np.mean(physical)),
                            reference_forward_m_s=[val(ref,shift) for shift in range(-4,5)],
                            initial_slip_m_s=e['slip_first20_m_s']))
        report['seeds'][seed]=dict(completed=ep.result['route_success'],steps=ep.steps,events=out)
        atomic_json(d/f'{args.name}-{args.first}-{args.count}.json',report)
        print(args.name,seed,len(out),flush=True)


if __name__=='__main__':
    main()

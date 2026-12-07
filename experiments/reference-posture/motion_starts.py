"""Paired full-length straight and weaving trials with shoulder, head and slip measurements."""
import argparse
from pathlib import Path

import numpy as np
import torch

from gait import gait_metrics
from pole_task.source_runtime import run_source_episode
from refine import NaturalActor
from screen import OUT, atomic_json, bundle, digest, metrics, trace
from search import read
from start_height import measures
from start_offset import OffsetEnvironment, draw_offsets


def measure_trial(actor,robot,motions,case,clip,d,name,seed,xy,yaw,axial,joints=False):
    xml=d/f'{name}.xml'
    env=OffsetEnvironment(case,xml,robot,seed=seed,offset_xy=xy,yaw_deg=yaw)
    ep=run_source_episode(actor,robot,motions,case,clip,xml,start_frame=0,seed=seed,environment=env)
    row=dict(seed=seed,xy=xy.tolist(),yaw=float(yaw),steps=ep.steps,completed=ep.result['route_success'],
             slip_m_s=ep.result['foot_slip_mean_m_s'])
    if ep.steps>=64:
        q=ep.states[:,:29]
        ref=case.qpos[:len(q)]
        visible=metrics(trace(q,ref,env.model))
        gait=gait_metrics(ep,robot)['gait']
        row.update(head_fast_deg=visible['highpass4_rms'][0],shoulder_fast_cm=visible['highpass4_rms'][1],
                   shoulder_span_cm=visible['shoulder_span_cm'],pelvis_span_deg=gait['actual_roll_span_deg'],
                   torso_error_deg=gait['torso_roll_error_rms_deg'],**measures(q,ref))
        if axial:
            from axial_motion import measure
            row['turning']=measure(env.model,q,ref)
            for phase in ('touchdown','liftoff'):
                row[phase+'_m_s']=ep.result['foot_slip_phases'][phase]['slip_mean_m_s']
        if joints:
            from joint_smoothness import regions
            body=regions(q,ref,ep.actions)
            ankles=body['ankles']
            row.update(ankle_fast_deg=ankles['tracking_fast_deg'],ankle_command_fast_deg=ankles['command_fast_deg'],
                       arm_tracking_deg=float(np.sqrt(np.mean(np.rad2deg(q[:,21:29]-ref[:,21:29])**2))),
                       arm_fast_deg=body['arms']['tracking_fast_deg'],
                       reloading_m_s=ep.result['foot_slip_phases']['sustained_continuity']['reloading']['slip_mean_m_s'])
    return row


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('heads',type=Path,nargs='+')
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--count',type=int,required=True)
    parser.add_argument('--axial',action='store_true',help='Include left turns and gait-frequency heading errors')
    parser.add_argument('--joint-holdout',action='store_true',help='Include all five routes and ankle tracking, command and reloading measurements')
    parser.add_argument('--exported',action='store_true',help='Evaluate the frozen TorchScript policy, including episode reset')
    args=parser.parse_args()
    if args.count<1: parser.error('count must be positive')
    torch.set_num_threads(1)
    data=bundle(OUT/'support-height-r21')
    robot,motions,cases,_=data
    for head in args.heads:
        prefix='axial-motion' if args.axial else 'motion'
        if args.joint_holdout:prefix='joint-motion'
        d=head.parent/f'{prefix}-{head.stem}-{args.seed}-{args.count}'
        d.mkdir(exist_ok=True)
        path=d/'rows.json'
        sha=digest(head)
        out=read(path) if path.exists() else dict(head_sha256=sha,routes={})
        assert out['head_sha256']==sha
        if args.exported:
            actor=torch.jit.load(str(head),map_location='cpu').eval()
        else:
            actor=NaturalActor(data,True).eval()
            actor.load_head(torch.load(head,weights_only=True))
        routes=('straight','nominal-01','left_turn') if args.axial else ('straight','nominal-01')
        if args.joint_holdout:routes=('eval-01','left_turn','nominal-01','straight','right_turn')
        for name in routes:
            case=cases[name]
            clip=next(i for i,c in enumerate(motions.cases) if c.identity==case.identity)
            rows=out['routes'].setdefault(name,[])
            assert len(rows)<=args.count
            for i in range(args.count):
                seed=args.seed+i
                xy,yaw=draw_offsets(np.random.default_rng(seed),1)
                if i<len(rows):
                    assert (rows[i]['seed'],rows[i]['xy'],rows[i]['yaw'])==(seed,xy[0].tolist(),float(yaw[0]))
                    continue
                row = measure_trial(actor,robot,motions,case,clip,d,name,seed,xy[0],yaw[0],
                                    args.axial or args.joint_holdout,args.joint_holdout)
                rows.append(row)
                atomic_json(path,out)
            print(head.parent.name,head.stem,name,sum(r['completed'] for r in rows),'/',len(rows),flush=True)


if __name__=='__main__':
    main()

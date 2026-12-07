"""Measure whole-limb coordination on the exact trajectories used for the videos."""
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from pole_task import ROOT
from pole_task.arm_swing import arm_coordination_metrics
from pole_task.source_profile import SourcePoleRobot
from pole_task.source import source_robot_xml

OUT=ROOT/'outputs/arm-coordination-1205'
sys.path.append(str(ROOT/'outputs/pose-optimization-1205/method'))
from q1_dec05_pose import series


def analyze(directory):
    results={}
    for f in sorted(directory.glob('*.npz')):
        model=mujoco.MjModel.from_xml_path(str(f.with_suffix('.xml')))
        with np.load(f) as d:
            state=d['state']
            ref=d['ref'][:len(state)]
        target=np.zeros_like(state)
        target[:,:29]=ref
        # MuJoCo's free-joint angular velocity is body-local; stored states are world-frame.
        actual_vel=state[:,29:57].astype(float)
        actual_vel[:,3:6]=Rotation.from_quat(state[:,3:7],scalar_first=True).inv().apply(actual_vel[:,3:6])
        ref_vel=np.zeros_like(actual_vel)
        for t in range(len(ref)):
            i,j=max(t-1,0),min(t+1,len(ref)-1)
            mujoco.mj_differentiatePos(model,ref_vel[t],(j-i)*.02,ref[i].astype(float),ref[j].astype(float))
        def yaw_momentum_corr(q,v):
            s=series(model,q,v)[25:]
            return float(np.corrcoef(s[:,7],s[:,8])[0,1])
        def shoulder_hip_lag(poses):
            # Compare both signals on the same interior frames at every possible lag.
            lag_steps=np.arange(-8,9)
            output=[]
            for arm,hip in ((21,13),(25,7)):
                arm_pitch=poses[25:,arm]
                hip_pitch=poses[25:,hip]
                corr=[np.corrcoef(arm_pitch[8+dt:len(arm_pitch)-8+dt], hip_pitch[8:-8])[0,1]
                      for dt in lag_steps]
                output.append(int(20*lag_steps[np.argmax(corr)]))
            return output
        results[f.stem]=dict(shoulder_lag_ms=shoulder_hip_lag(state),ref_shoulder_lag_ms=shoulder_hip_lag(ref),
                             arm_leg_yaw_momentum_r=yaw_momentum_corr(state[:,:29],actual_vel),
                             ref_arm_leg_yaw_momentum_r=yaw_momentum_corr(ref,ref_vel),
                             **arm_coordination_metrics(robot,torch.from_numpy(state[25:]),torch.from_numpy(target[25:])))
    return results


if __name__=='__main__':
    robot=SourcePoleRobot(source_robot_xml(ROOT/'courses/pole-weaving/pole_task/source_manifest.json'))
    result={name:analyze(OUT/name) for name in sys.argv[1:]}
    (OUT/'replay-metrics.json').write_text(json.dumps(result,indent=2)+'\n')

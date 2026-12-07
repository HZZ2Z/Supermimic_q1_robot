"""Shoulder/head sway in the registered course, and fast motion at 50 Hz."""
import json
from pathlib import Path
import sys

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/pelvis-counterroll-1205'
BASE=ROOT/'outputs/arm-coordination-1205/g0.00'


def trace(q, ref, model):
    data=mj.MjData(model)
    ref_yaw=Rotation.from_quat(ref[:,3:7],scalar_first=True).as_euler('ZYX')[:,0]
    yaw=gaussian_filter1d(np.unwrap(ref_yaw),20)
    lateral=np.column_stack((-np.sin(yaw),np.cos(yaw)))
    samples=[]
    for i,pose in enumerate(q):
        data.qpos[:]=pose
        mj.mj_kinematics(model,data)
        mat=data.body('head_link').xmat.reshape(3,3)
        roll=np.rad2deg(np.arctan2(mat[2,1],mat[2,2]))
        zdiff=data.body('left_shoulder_pitch_link').xpos[2]-data.body('right_shoulder_pitch_link').xpos[2]
        head=data.body('head_link').xpos[:2]
        samples.append([roll,100*zdiff,100*np.dot(head-pose[:2],lateral[i]),
                        100*np.dot(head-ref[i,:2],lateral[i])])
    return np.asarray(samples)


def metrics(series):
    span=np.diff(np.percentile(series[25:],[5,95],axis=0),axis=0)[0]
    def fast(freq):
        hp=sosfiltfilt(butter(4,freq,fs=50,btype='highpass',output='sos'),series,axis=0)
        return np.sqrt(np.mean(hp[25:-25]**2,axis=0)).tolist()
    return dict(roll_deg=span[0],shoulder_span_cm=span[1],head_rel_pelvis_span_cm=span[2],
                head_rel_path_span_cm=span[3],highpass4_rms=fast(4),highpass6_rms=fast(6))


def analyze(directory):
    data={}
    for file in sorted(directory.glob('*.npz')):
        with np.load(file) as d:
            ref,q,act=d['ref'],d['state'][:,:29],d['actions']
        assert len(ref)==len(q)==len(act)+1
        model=mj.MjModel.from_xml_path(str(file.with_suffix('.xml')))
        actual=trace(q,ref,model)
        reference=trace(ref,ref,model)
        da=np.diff(act,axis=0)[24:]
        row=dict(actual=metrics(actual),reference=metrics(reference),
                 action_delta_penalty=float(.08*np.mean(da**2)),
                 action_delta_rms=float(np.sqrt(np.mean(da**2))),
                 torso_roll_rmse_deg=float(np.sqrt(np.mean((actual[25:,0]-reference[25:,0])**2))))
        data[file.stem]=row
    assert len(data)==5
    return data


if __name__=='__main__':
    directory=BASE if sys.argv[1]=='parent' else OUT/'five'
    data=analyze(directory)
    (OUT/(sys.argv[1]+'-motion.json')).write_text(json.dumps(data,indent=2)+'\n')
    for k in ('straight','nominal-01'):
        r=data[k]
        print(k,r)

"""Measure pelvis and shoulder turning at gait frequencies along the same course."""
import argparse

import mujoco as mj
import numpy as np
from scipy.signal import butter, sosfiltfilt

from screen import OUT,atomic_json


def signals(model,poses):
    data=mj.MjData(model)
    ids=[model.body(name).id for name in ('pelvis','left_shoulder_pitch_link','right_shoulder_pitch_link')]
    angles=[]
    for q in poses:
        data.qpos[:]=q
        mj.mj_kinematics(model,data)
        rot=data.xmat[ids[0]].reshape(3,3)
        line=data.xpos[ids[1]]-data.xpos[ids[2]]
        pelvis=np.arctan2(rot[1,0],rot[0,0])
        shoulders=np.arctan2(-line[0],line[1])
        angles.append((pelvis,shoulders,shoulders-pelvis))
    return np.rad2deg(np.unwrap(angles,axis=0))


def measure(model,actual,reference):
    a,b=signals(model,actual),signals(model,reference)
    band=butter(3,[.5,3.],fs=50.,btype='bandpass',output='sos')
    def gait(x):
        return sosfiltfilt(band,x,axis=0)[25:-25]
    ag,bg=gait(a),gait(b)
    def span(x):
        return np.percentile(x,95,axis=0)-np.percentile(x,5,axis=0)
    result={}
    for i,name in enumerate(('pelvis_yaw','shoulder_line_yaw','shoulder_relative_to_pelvis')):
        result[name]=dict(actual_gait_span_deg=float(span(ag)[i]),reference_gait_span_deg=float(span(bg)[i]),
                          gait_tracking_error_deg=float(np.sqrt(np.mean((ag[:,i]-bg[:,i])**2))))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('evaluations',nargs='+')
    a=p.parse_args()
    for name in a.evaluations:
        d=OUT/name;rows={}
        for case in ('straight','nominal-01','left_turn'):
            model=mj.MjModel.from_xml_path(str(d/f'{case}.xml'))
            with np.load(d/f'{case}.npz') as f:
                rows[case]=measure(model,f['state'][:,:29],f['ref'][:len(f['state'])])
        atomic_json(d/'axial-motion.json',rows)
        print(name,[(k,round(v['pelvis_yaw']['gait_tracking_error_deg'],2),
                        round(v['shoulder_line_yaw']['gait_tracking_error_deg'],2)) for k,v in rows.items()])

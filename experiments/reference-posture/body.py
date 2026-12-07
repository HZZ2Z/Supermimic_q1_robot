"""Whole-body landmark errors in the world axes, after subtracting pelvis translation only."""
import argparse
from pathlib import Path
import mujoco as mj
import numpy as np
from screen import DEV,OUT,PARENT,atomic_json

GROUPS={'wrists':['left_wrist_yaw_link','right_wrist_yaw_link'],
        'shoulders':['left_shoulder_pitch_link','right_shoulder_pitch_link'],
        'ankles':['left_ankle_roll_link','right_ankle_roll_link'],
        'knees':['left_knee_link','right_knee_link'],'head':['head_link']}

def measure(directory,case):
    model=mj.MjModel.from_xml_path(str(directory/f'{case}.xml'))
    data=mj.MjData(model)
    with np.load(directory/f'{case}.npz') as f:
        q=f['state'][:,:29]
        ref=f['ref']
    assert q.shape==ref.shape
    def points(poses):
        out=[]
        for pose in poses:
            data.qpos[:]=pose
            mj.mj_kinematics(model,data)
            out.append(data.xpos.copy()-pose[:3])
        return np.stack(out)
    error=100*(points(q)-points(ref))
    def calc(frames):
        return {name:float(np.sqrt(np.mean(np.sum(error[frames][:,[model.body(b).id for b in names]]**2,axis=-1))))
                for name,names in GROUPS.items()}
    return dict(all_frames_cm=calc(slice(None)),first_half_second_cm=calc(slice(0,25)),
                walking_cm=calc(slice(25,None)),root_height_drop_first_half_second_cm=float(100*(q[0,2]-q[:25,2].min())),
                reference_drop_first_half_second_cm=float(100*(ref[0,2]-ref[:25,2].min())))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('candidate')
    a=p.parse_args()
    d=OUT/a.candidate
    report={k:{n:measure(directory,n) for n in (*DEV,'eval-01')} for k,directory in
            [('0.45',PARENT.parent/'five'),('candidate',d/'five')]}
    atomic_json(d/'landmarks.json',report)

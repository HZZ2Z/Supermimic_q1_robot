"""Learn short motion continuations from the four training motions, without policy weights."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from pole_task import COURSE_ROOT, ROOT
from pole_task.source_training import atomic_json, digest, load_training_cases

VISIBLE = 10
EXTRA = 20


def rotation(q):
    return Rotation.from_quat(q[..., [1,2,3,0]])


def wxyz(r):
    return r.as_quat()[..., [3,0,1,2]]


def local_pose(poses, anchor):
    inv = rotation(anchor[3:7]).inv()
    return np.column_stack((inv.apply(poses[:,:3]-anchor[:3]),
                            (inv*rotation(poses[:,3:7])).as_rotvec(), poses[:,7:29]))


def features(visible):
    anchor=visible[-1]
    local=local_pose(visible[[0,3,6,9]],anchor)
    up=rotation(anchor[3:7]).inv().apply([0.,0.,1.])
    return np.r_[local.ravel(),up]


class Preview:
    def __init__(self, params):
        self.params=params

    @staticmethod
    def fit(x,y,seed):
        center=x.mean(0);scale=x.std(0).clip(.025)
        z=(x-center)/scale
        rng=np.random.default_rng(seed)
        proj=rng.normal(0,1/np.sqrt(z.shape[1]),(z.shape[1],384))
        bias=rng.uniform(-1,1,proj.shape[1])
        design=np.column_stack((np.ones(len(z)),z,np.tanh(z@proj+bias)))
        weights=np.linalg.solve(design.T@design+1.*np.eye(design.shape[1]),design.T@y)
        return Preview(dict(center=center,scale=scale,projection=proj,bias=bias,weights=weights))

    def predict(self, visible):
        p=self.params
        z=(features(visible)-p["center"])/p["scale"]
        y=np.r_[1.,z,np.tanh(z@p["projection"]+p["bias"])]@p["weights"]
        delta=y[:-1].reshape(EXTRA,28)
        anchor=visible[-1];r=rotation(anchor[3:7])
        extension=np.column_stack((anchor[:3]+r.apply(delta[:,:3]),
                                   wxyz(r*Rotation.from_rotvec(delta[:,3:6])),
                                   anchor[7:]+delta[:,6:]))
        if np.max(np.abs(visible[-1]-visible[-2]))<1e-7:
            extension[:]=anchor
        return extension,float(y[-1])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    cfg=json.loads((COURSE_ROOT/"pole_task/config-scratch-b.json").read_text())
    cfg["evaluation_case_ids"]=[]
    cases,_,_=load_training_cases(cfg,manifest_path=ROOT/cfg["manifest"])
    x=[];y=[];train=[];test=[]
    for case in cases:
        poses=case.qpos.astype(float);n=len(poses)
        for t in range(n-VISIBLE+1):
            visible=poses[t:t+VISIBLE]
            future=poses[np.minimum(np.arange(t+VISIBLE,t+VISIBLE+EXTRA),n-1)]
            local=local_pose(future,visible[-1]);local[:,6:]-=visible[-1,7:]
            idx=len(x);x.append(features(visible));y.append(np.r_[local.ravel(),visible[-1,2]])
            # Reserve a contiguous portion of each source clip; exclude adjacent overlapping windows.
            lo,hi=int(.55*n),int(.78*n)
            if t>=lo and t+VISIBLE+EXTRA<=hi:test.append(idx)
            elif t+VISIBLE+EXTRA<=lo or t>=hi:train.append(idx)
    x,y=np.stack(x),np.stack(y)
    tmp=Preview.fit(x[train],y[train],20261103)
    p=tmp.params;z=(x[test]-p["center"])/p["scale"]
    predicted=np.column_stack((np.ones(len(z)),z,np.tanh(z@p["projection"]+p["bias"])))@p["weights"]
    err=(predicted[:,:-1]-y[test,:-1]).reshape(-1,EXTRA,28)
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"preview.npz",**Preview.fit(x,y,20261103).params)
    report={"method":"random_feature_motion_regression","checkpoint_inputs":[],"seed":20261103,
            "reference_sha256":{c.case_id:c.sha256 for c in cases},"windows":len(x),"validation_windows":len(test),
            "validation_20step_root_xyz_rmse_m":float(np.sqrt(np.mean(np.sum(err[:,-1,:3]**2,axis=1)))),
            "validation_20step_joint_rmse_rad":float(np.sqrt(np.mean(err[:,-1,6:]**2))),
            "validation_anchor_height_rmse_m":float(np.sqrt(np.mean((predicted[:,-1]-y[test,-1])**2))),
            "model_sha256":digest(out/"preview.npz"),"code_sha256":digest(Path(__file__))}
    atomic_json(out/"fit.json",report)
    print(report,flush=True)


if __name__=="__main__":
    main()

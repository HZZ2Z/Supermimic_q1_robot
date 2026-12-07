"""Estimate the repeatable low-frequency torso error from public reference joints."""
import argparse

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

from screen import DEV, OUT, atomic_json, bundle, mj, trace


def features(joints):
    # Three public preview poses, expressed as offsets and two 80 ms changes.
    return torch.cat((joints[:,0],joints[:,1]-joints[:,0],joints[:,2]-joints[:,1]),-1)


def fit(x,y):
    center=x.mean(0)
    scale=x.std(0).clip(.04)
    z=np.column_stack((np.ones(len(x)),(x-center)/scale))
    penalty=np.eye(z.shape[1])*len(x)*.02
    penalty[0,0]=0.
    w=np.linalg.solve(z.T@z+penalty,z.T@y)
    return center,scale,w


def predict(model,x):
    center,scale,w=model
    return w[0]+((x-center)/scale)@w[1:]


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source')
    p.add_argument('dest')
    a=p.parse_args()
    source,d=OUT/a.source,OUT/a.dest
    d.mkdir(exist_ok=True)
    zero=bundle(d)[0].default_q.cpu().numpy().reshape(22)[:14]
    cases={}
    for name in DEV:
        f=np.load(source/f'{name}.npz')
        q,r=f['state'][:,:29],f['ref']
        assert len(q)==len(r)
        model=mj.MjModel.from_xml_path(str(source/f'{name}.xml'))
        diff=np.radians(trace(r,r,model)[:,0]-trace(q,r,model)[:,0])
        target=sosfiltfilt(butter(3,2.5,fs=50,output='sos'),diff)
        # Allow two decisions (40 ms) for the waist servo to affect the torso.
        t=np.arange(25,len(q)-25)
        poses=r[t[:,None]+np.array([1,5,9]),7:21]-zero
        x=features(torch.as_tensor(poses)).numpy()
        cases[name]=(x,target[t+2])
    def train(names):
        x,y=zip(*(cases[k] for k in names))
        return fit(np.concatenate(x),np.concatenate(y))
    cv={}
    for k,(x,y) in cases.items():
        est=predict(train([v for v in DEV if v!=k]),x)
        cv[k]=dict(reference_rms_deg=float(np.rad2deg(np.mean(y*y)**.5)),
                   heldout_rmse_deg=float(np.rad2deg(np.mean((y-est)**2)**.5)),
                   correlation=float(np.corrcoef(y,est)[0,1]))
    center,scale,w=train(DEV)
    np.savez(d/'reference-correction.npz',center=center,scale=scale,weights=w)
    atomic_json(d/'blocked-fit.json',cv)
    print(cv)

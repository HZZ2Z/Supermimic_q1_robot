from types import SimpleNamespace

import numpy as np
from scipy.signal import butter, lfilter, lfilter_zi

from highfreq import RatePenalty


def pose(angles):
    q=np.zeros((len(angles),29))
    q[:,3]=1
    q[:,19]=angles
    return q


def test_filter_alignment_and_episode_isolation():
    t=np.arange(160)*.02
    ref=.1*np.sin(2*np.pi*t)
    error=.03*np.sin(2*np.pi*7*t)
    cases=[SimpleNamespace(qpos=pose(ref))]
    filt=RatePenalty(cases,2)
    filt.reset([0,1],pose([ref[0],ref[0]]),np.zeros(2,int),np.zeros(2,int))
    result=[]
    for i in range(1,len(t)):
        frame=np.array([i,i])
        result.append(filt.update(pose([ref[i]+error[i],ref[i]]),np.zeros(2,int),frame))
        if i==60:
            filt.reset([1],pose([ref[i]+1]),np.zeros(1,int),frame[1:])
    result=np.array(result)
    b,a=butter(2,4,fs=50,btype='highpass')
    rate=np.diff(error)/.02
    out,_=lfilter(b,a,rate,zi=lfilter_zi(b,a)*rate[0])
    np.testing.assert_allclose(result[:,0],-np.expm1(-(out/np.deg2rad(30))**2),atol=1e-12)
    np.testing.assert_allclose(result[:61,1],0,atol=1e-12)

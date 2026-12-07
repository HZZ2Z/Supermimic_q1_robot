"""Compare fixed-route joint motion and command high frequencies against the original reference."""
import argparse

import numpy as np
from scipy.signal import butter,sosfiltfilt

from pole_task.source_profile import SOURCE_ACTION_SCALE
from screen import OUT,DEV,atomic_json,digest


def regions(actual,reference,actions):
    assert len(actual)==len(actions)+1 and len(actual)>51
    filt=butter(4,4.,fs=50.,btype='highpass',output='sos')
    def fast(x):
        return sosfiltfilt(filt,np.rad2deg(x),axis=0)[25:-25]
    error=fast(actual[:,7:29]-reference[:,7:29])
    command=fast(actions*SOURCE_ACTION_SCALE)
    groups=dict(hips=[0,1,2,6,7,8],knees=[3,9],ankles=[4,5,10,11],waist=[12,13],arms=list(range(14,22)))
    return {
        k:dict(tracking_fast_deg=float(np.sqrt((error[:,ix]**2).mean())),
               command_fast_deg=float(np.sqrt((command[:,ix]**2).mean()))) for k,ix in groups.items()}


def measure(path):
    with np.load(path) as f:
        actual=f['state'][:,:29]
        return dict(frames=len(actual),trace_sha=digest(path),
                    regions=regions(actual,f['ref'][:len(actual)],f['actions']))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('runs',nargs='+')
    args=parser.parse_args()
    for run in args.runs:
        folder=OUT/run
        report={k:measure(folder/f'{k}.npz') for k in DEV}
        atomic_json(folder/'joint-smoothness.json',report)
        print(run,[(k,round(v['tracking_fast_deg'],3)) for k,v in report['nominal-01']['regions'].items()])

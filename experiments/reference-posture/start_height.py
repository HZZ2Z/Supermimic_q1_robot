"""Paired pelvis height through the first half-second of the course."""
import argparse
import numpy as np
from screen import DEV, OUT, atomic_json


def measures(states, reference):
    n=min(len(states),len(reference))
    if n<26:
        raise ValueError('Startup comparison needs at least half a second')
    error=100*(states[:n,2]-reference[:n,2])
    early=error[:26]
    lowest=int(np.argmin(early))
    recovered=next((i for i in range(lowest,min(51,len(error))-4)
                    if np.all(np.abs(error[i:i+5])<=.5)),None)
    return dict(worst_below_cm=float(max(0.,-early[lowest])), time_of_minimum_s=lowest*.02,
                rms_cm=float(np.sqrt(np.mean(early**2))), end_error_cm=float(early[-1]),
                recovery_s=None if recovered is None else (recovered-lowest)*.02)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('evaluation',nargs='+')
    args=p.parse_args()
    for name in args.evaluation:
        d=OUT/name
        rows={}
        for k in DEV:
            with np.load(d/f'{k}.npz') as f:
                rows[k]=measures(f['state'],f['ref'])
        atomic_json(d/'startup-height.json',rows)
        print(name,[(k,round(v['worst_below_cm'],2),round(v['rms_cm'],2),v['recovery_s']) for k,v in rows.items()])

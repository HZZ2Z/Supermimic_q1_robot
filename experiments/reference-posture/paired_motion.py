"""Compare exported policies on the same complete set of sampled starts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read_rows(file):
    doc=json.loads(file.read_text())
    policy_name=file.parent.name.removeprefix('axial-motion-').removeprefix('joint-motion-').rsplit('-',2)[0]
    policy=file.parent.parent/(policy_name+'.pt')
    if hashlib.sha256(policy.read_bytes()).hexdigest()!=doc['head_sha256']:
        raise ValueError(f'Stale rollout: {file}')
    return doc


def compare(base,trial):
    if base['routes'].keys()!=trial['routes'].keys():
        raise ValueError('Route lists differ')
    result={}
    for name,old in base['routes'].items():
        new=trial['routes'][name]
        if not old or len({x['seed'] for x in old})!=len(old):
            raise ValueError(f'Missing or repeated starts on {name}')
        pairs=list(zip(old,new,strict=True))
        if any((a['seed'],a['xy'],a['yaw'])!=(b['seed'],b['xy'],b['yaw']) for a,b in pairs):
            raise ValueError(f'Unmatched starts on {name}')
        eligible=[(a,b) for a,b in pairs if a['completed'] and b['completed']]
        stats={}
        if eligible:
            draws=np.random.default_rng(20261206).integers(0,len(eligible),(10000,len(eligible)))
            keys=['head_fast_deg','shoulder_fast_cm','torso_error_deg','slip_m_s','touchdown_m_s','liftoff_m_s']
            if 'ankle_fast_deg' in eligible[0][0] or 'ankle_fast_deg' in eligible[0][1]:
                keys+=['ankle_fast_deg','ankle_command_fast_deg','reloading_m_s']
            if all('arm_tracking_deg' in row for pair in eligible for row in pair):
                keys+=['arm_tracking_deg','arm_fast_deg']
            turning=('pelvis_yaw','shoulder_line_yaw','shoulder_relative_to_pelvis')
            if 'turning' in eligible[0][0] or 'turning' in eligible[0][1]:
                keys.extend(turning)
            for key in keys:
                if key in turning:
                    a,b=np.asarray([[row['turning'][key]['gait_tracking_error_deg'] for row in pair] for pair in eligible]).T
                else:
                    a,b=np.asarray([(x[key],y[key]) for x,y in eligible]).T
                diff=b-a
                stats[key]=dict(baseline=float(a.mean()),candidate=float(b.mean()),delta=float(diff.mean()),
                                improved=int((diff<0).sum()),bootstrap_95=np.quantile(diff[draws].mean(1),[.025,.975]).tolist())
        result[name]=dict(count=len(old),baseline_complete=sum(x['completed'] for x in old),
                          candidate_complete=sum(x['completed'] for x in new),both_complete=len(eligible),metrics=stats)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('baseline',type=Path)
    parser.add_argument('candidate',type=Path)
    args=parser.parse_args()
    a,b=map(read_rows,(args.baseline,args.candidate))
    _,first,count=args.candidate.parent.name.rsplit('-',2)
    exp=list(range(int(first),int(first)+int(count)))
    if any([r['seed'] for r in rows]!=exp for rows in b['routes'].values()):
        raise ValueError('Candidate file contains incomplete or unrelated seeds')
    results=compare(a,b)
    out=args.candidate.parent/f"comparison-{a['head_sha256'][:10]}.json"
    out.write_text(json.dumps(dict(baseline_sha=a['head_sha256'],candidate_sha=b['head_sha256'],routes=results),indent=2)+'\n')
    for key,route in results.items():
        print(key,route['candidate_complete'],'/',route['count'],{k:round(v['delta'],5) for k,v in route['metrics'].items()})

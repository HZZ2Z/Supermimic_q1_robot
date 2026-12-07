"""Check that training provenance, all gates, and paired tests agree."""
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from run import OUT,OLD,PRIOR,PARENT,ROOT,DEV,read
from pole_task.source_training import digest,atomic_json,source_acceptance
from gait import posture_rank

lock=read(OUT/'lock.json')
base_archive=PRIOR/'final/selected'
base_course=read(base_archive/'course/evaluation.json')
course=read(OUT/'course/evaluation.json')
assert lock['sha256']==digest(OUT/'candidate.pt')==course['checkpoint']['checkpoint_sha256']
assert lock['parent_sha256']==digest(PARENT)==base_course['checkpoint']['checkpoint_sha256']
old=torch.load(PARENT,weights_only=True,map_location='cpu')['actor']
new=torch.load(OUT/'candidate.pt',weights_only=True,map_location='cpu')['actor']
assert set(new)-set(old)=={'pelvis_counterroll_gain'} and all(torch.equal(v,new[k]) for k,v in old.items())
assert new['torso_gain'].item()==.125 and np.isclose(new['pelvis_counterroll_gain'].item(),lock['gain'])
assert len(course['episodes'])==40
for x,y in zip(course['episodes'],base_course['episodes'],strict=True):
    assert x['initial_conditions']==y['initial_conditions'] and x['seed']==y['seed'] and x['reference_id']==y['reference_id'] and x.get('status')!='invalid'
extra=read(OUT/'independent24/rows.json')
parent_extra=read(base_archive/'independent-24.json')
assert len(extra)==24 and parent_extra['sha256']==digest(PARENT)
for x,y in zip(extra,parent_extra['rows'],strict=True):
    assert all(x[k]==y[k] for k in ('seed','offset_xy','yaw_deg'))
guard=read(PRIOR/'posture-protocol.json')
cfg=read(ROOT/'courses/pole-weaving/pole_task/config.json')
summary={}
for name,d,formal,additional in [('parent',OLD,base_course,parent_extra['rows']),('candidate',OUT/'five',course,extra)]:
    rows=read(d/'five.json')
    assert len(rows)==5
    for case,r in rows.items():
        assert r['reference_id']==read(OLD/'five.json')[case]['reference_id']
    dev={k:rows[k] for k in DEV}
    summary[name]=dict(five_pass=bool(source_acceptance(rows,cfg) and all(r['success'] for r in rows.values())),
                       dev_posture_guard=bool(posture_rank(dev,[],guard['baseline'],guard['guard'])[0]),
                       mean_slip=mean(r['foot_slip_mean_m_s'] for r in rows.values()),
                       left_steps=rows['left_turn']['steps'],left_slip=rows['left_turn']['foot_slip_mean_m_s'],
                       left_pelvis_span=rows['left_turn']['gait']['actual_roll_span_deg'],
                       course_passes=formal['overall']['successes'],course_score=formal['task_score_out_of_15'],
                       independent_passes=sum(x['route_success'] for x in additional),
                       course_failures=[(x['seed'],x['failure_reason'],x['steps']) for x in formal['episodes'] if not x['success']],
                       independent_failures=[x for x in additional if not x['route_success']])
for case in ('straight','nominal-01'):
    with np.load(OUT/'five'/f'{case}.npz') as validation, np.load(OUT/f"g{lock['gain']:.3f}"/f'{case}.npz') as replay, np.load(OLD/f'{case}.npz') as parent:
        assert np.array_equal(replay['state'],validation['state']) and np.array_equal(replay['ref'],parent['ref'])
        assert np.array_equal(replay['actions'],validation['actions'])
summary['motion']={name:read(OUT/f'{name}-motion.json') for name in ('parent','candidate')}
x=summary['candidate']
summary['accepted']=bool(lock['full'] and lock['guard'] and lock['both'] and lock['development_counts']==[8,16] and
                         x['five_pass'] and x['dev_posture_guard'] and x['left_steps']==298 and x['course_passes']==40 and x['independent_passes']==24)
summary['lock']=lock
atomic_json(OUT/'results.json',summary)
print({k:v for k,v in summary.items() if k!='motion'})

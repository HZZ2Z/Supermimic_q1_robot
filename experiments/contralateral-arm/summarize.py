"""Verify paired evaluations and summarize the locked arm-only experiment."""
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from pole_task import ROOT
from pole_task.source_training import digest

OUT=ROOT/'outputs/arm-coordination-1205'
PRIOR=ROOT/'outputs/pose-optimization-1205/final/selected'


def read(path):
    return json.loads(path.read_text())


def summary(rows,whole_limb):
    return dict(
        complete=sum(bool(r['success']) for r in rows.values()),
        shoulder_hip_error_deg=mean(r['coordination']['pair_rmse_deg'] for r in rows.values()),
        shoulder_absolute_error_deg=mean(r['coordination']['pitch_rmse_deg'] for r in rows.values()),
        loaded_slip_m_s=mean(r['foot_slip_mean_m_s'] for r in rows.values()),
        loaded_slip_fraction=mean(r['foot_slip_fraction'] for r in rows.values()),
        torso_roll_error_deg=mean(r['gait']['torso_roll_error_rms_deg'] for r in rows.values()),
        wrist_ankle_relative_error=mean(mean(v['arm_leg_error']) for v in whole_limb.values()),
        left_turn=dict(steps=rows['left_turn']['steps'],success=rows['left_turn']['success'],
                       loaded_slip_m_s=rows['left_turn']['foot_slip_mean_m_s'],
                       pelvis_roll_span_deg=rows['left_turn']['gait']['actual_roll_span_deg'],
                       torso_roll_span_deg=rows['left_turn']['gait']['actual_torso_roll_span_deg']),
    )


def main():
    lock=read(OUT/'lock.json')
    before=ROOT/'logs/q1-pole-weaving-scratch/posture-cal125/best.pt'
    after=OUT/'candidate.pt'
    assert digest(before)==lock['parent_sha256'] and digest(after)==lock['sha256']
    b_weights=torch.load(before,map_location='cpu',weights_only=True)['actor']
    a_weights=torch.load(after,map_location='cpu',weights_only=True)['actor']
    assert set(a_weights)-set(b_weights)=={'contralateral_gain'}
    assert all(torch.equal(v,a_weights[k]) for k,v in b_weights.items())
    assert a_weights['torso_gain'].item()==.125 and a_weights['contralateral_gain'].item()==lock['gain']
    label=f"phase-g{lock['gain']:.2f}"
    limbs=read(OUT/'replay-metrics.json')
    parent_rows=read(OUT/'g0.00/five.json')
    trial_rows=read(OUT/label/'five.json')
    for name,row in parent_rows.items():
        old=read(PRIOR/'five.json')['cases'][name]
        assert row['reference_id']==trial_rows[name]['reference_id']==old['reference_id']
        assert row['steps']==old['steps'] and row['foot_slip_mean_m_s']==old['foot_slip_mean_m_s']
        with np.load(OUT/'g0.00'/f'{name}.npz') as x,np.load(OUT/label/f'{name}.npz') as y:
            assert np.array_equal(x['ref'],y['ref'])
    base=summary(parent_rows,limbs['g0.00'])
    trial=summary(trial_rows,limbs[label])
    base_course=read(PRIOR/'course/evaluation.json')
    trial_course=read(OUT/'course/evaluation.json')
    assert trial_course['checkpoint']['checkpoint_sha256']==digest(after)
    assert base_course['checkpoint']['checkpoint_sha256']==digest(before)
    assert len(trial_course['episodes'])==len(base_course['episodes'])==40
    for x,y in zip(base_course['episodes'],trial_course['episodes'],strict=True):
        assert x['seed']==y['seed'] and x['initial_conditions']==y['initial_conditions']
        assert x['reference_id']==y['reference_id'] and y.get('status')!='invalid'
    old=read(PRIOR/'independent-24.json')
    assert old['sha256']==digest(before)
    starts=read(OUT/label/'independent24.json')
    assert len(starts)==len(old['rows'])==24
    for x,y in zip(old['rows'],starts,strict=True):
        assert all(x[k]==y[k] for k in ('seed','offset_xy','yaw_deg'))
    for table,course,extra in ((base,base_course,old['rows']),(trial,trial_course,starts)):
        table.update(course_passes=course['overall']['successes'],course_score=course['task_score_out_of_15'],
                     course_events=course['overall']['event_counts'],
                     independent_passes=sum(x['route_success'] for x in extra))
    report=dict(parent=base,candidate=trial,lock=lock,
                candidate_course_failures=[{k:r[k] for k in ('seed','steps','failure_reason')}
                                           for r in trial_course['episodes'] if not r['success']],
                candidate_independent_failures=[r for r in starts if not r['route_success']])
    (OUT/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()

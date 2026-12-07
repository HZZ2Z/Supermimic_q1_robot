import sys

import numpy as np
import torch

from evaluate import OUT, PRIOR, BASE, PARENT, PARENT_SHA, DEV, ROUTES, ROOT, read, path_for, rate_stats
from pole_task.source_training import atomic_json, digest, source_acceptance
from gait import posture_rank
from motion import metrics, trace
import mujoco as mj


def describe(d):
    report={}
    for c in ROUTES:
        with np.load(d/f'{c}.npz') as t:
            q,ref=t['state'][:,:29],t['ref']
            model=mj.MjModel.from_xml_path(str(d/f'{c}.xml'))
            s=trace(q,ref,model)
            truth=trace(ref,ref,model)
            report[c]=dict(rate_error_deg_s=rate_stats(q,ref),actual=metrics(s),reference=metrics(truth))
    return report


def main():
    lock=read(OUT/'lock.json')
    assert digest(PARENT)==PARENT_SHA==lock['parent_sha256']
    assert digest(OUT/'candidate.pt')==lock['sha256']
    parent=torch.load(PARENT,weights_only=True,map_location='cpu')['actor']
    from evaluate import WEIGHTS, UPDATES
    for weight in WEIGHTS:
        start=torch.load(path_for(weight,0),weights_only=True,map_location='cpu')
        final=torch.load(path_for(weight,UPDATES[-1]),weights_only=True,map_location='cpu')
        assert float(weight)==final['identity']['hf_weight']
        assert start['actor'].keys()==parent.keys()
        assert all(torch.equal(t,start['actor'][k]) for k,t in parent.items())
        assert any(not torch.equal(t,final['actor'][k]) for k,t in parent.items() if k.startswith('network.'))
        assert torch.equal(final['actor']['torso_gain'],parent['torso_gain'])
    assert digest(path_for('0',lock['update']))==lock['control_sha256']
    prior=PRIOR/'final/selected'
    original=read(prior/'course/evaluation.json')
    course=read(OUT/'course/evaluation.json')
    assert original['checkpoint']['checkpoint_sha256']==PARENT_SHA
    assert course['checkpoint']['checkpoint_sha256']==lock['sha256']
    assert len(course['episodes'])==40
    for a,b in zip(original['episodes'],course['episodes'],strict=True):
        assert a['seed']==b['seed'] and a['initial_conditions']==b['initial_conditions'] and b.get('status')!='invalid'
    seeds=read(OUT/'independent24/rows.json')
    old=read(prior/'independent-24.json')
    assert old['sha256']==PARENT_SHA and len(seeds)==24
    for a,b in zip(old['rows'],seeds,strict=True):
        assert all(a[k]==b[k] for k in ('seed','offset_xy','yaw_deg'))
    five=read(OUT/'five/five.json')
    guard=read(PRIOR/'posture-protocol.json')
    local=bool(source_acceptance(five,read(ROOT/'courses/pole-weaving/pole_task/config.json')) and all(r['success'] for r in five.values()))
    stable=bool(posture_rank({k:five[k] for k in DEV},[],guard['baseline'],guard['guard'])[0])
    source=OUT/'development'/f"w{lock['weight']}-{lock['update']}"
    for c in DEV:
        with np.load(OUT/'five'/f'{c}.npz') as v,np.load(source/f'{c}.npz') as d,np.load(BASE/f'{c}.npz') as b:
            assert np.array_equal(v['state'],d['state']) and np.array_equal(v['ref'],b['ref'])
    control=OUT/'development'/f"w0-{lock['update']}"
    motion={k:describe(d) for k,d in [('parent',BASE),('control',control),('candidate',OUT/'five')]}
    successes=sum(r['route_success'] for r in seeds)
    passed=local and stable and five['left_turn']['steps']==298 and course['overall']['successes']==40 and successes==24
    result=dict(lock=lock,motion=motion,course_passes=course['overall']['successes'],independent_passes=successes,
                course_score=course['task_score_out_of_15'],course_events=course['overall']['event_counts'],
                independent_failures=[r for r in seeds if not r['route_success']],five_pass=local,posture_guard=stable,
                left_steps=five['left_turn']['steps'],left_slip=five['left_turn']['foot_slip_mean_m_s'],
                five_slip=float(np.mean([r['foot_slip_mean_m_s'] for r in five.values()])),formal_pass=passed,
                accepted=bool(passed and lock['qualifies'] and lock['counts']==[8,16]))
    atomic_json(OUT/'results.json',result)
    print({k:v for k,v in result.items() if k!='motion'})
    for k,rows in motion.items():
        print(k,[(c,round(r['rate_error_deg_s'],3),np.round(r['actual']['highpass4_rms'][:3],3).tolist()) for c,r in rows.items()])


if __name__=='__main__':
    if sys.argv[1:] == ['render']:
        from replay import render
        pick=read(OUT/'lock.json')
        for c in ROUTES:
            render(c,OUT/'five',output=OUT,control=OUT/'development'/f"w0-{pick['update']}",label=f"高频权重 {float(pick['weight']):g}")
    else:
        main()

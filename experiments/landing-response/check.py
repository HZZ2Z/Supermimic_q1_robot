"""Verify candidate lineage, task acceptance and measured changes against matched results."""
from statistics import mean
import torch
from search import *
from diagnose import ROUTES


def validate_actor(lock):
    actor,_=load_pole_actor(OUT/'candidate.pt','cpu')
    parent,_=load_pole_actor(PARENT,'cpu')
    assert all(torch.equal(t,actor.state_dict()[name]) for name,t in parent.state_dict().items())
    assert actor.torso_gain.item()==.125
    assert digest(PARENT)==PARENT_SHA==lock['parent_sha256']
    assert lock['sha256']==digest(OUT/'candidate.pt')
    if lock['preview']:
        teacher=torch.load(OUT/'learned.pt',weights_only=True,map_location='cpu')['actor']
        assert all(torch.equal(t,actor.state_dict()[k]) for k,t in teacher.items() if k.startswith('hip_preview_net.'))
    h=torch.zeros(3,10,78)
    h[:,:,49]=-1
    g=torch.arange(3*570,dtype=torch.float32).reshape(3,-1).sin()*.1
    with torch.no_grad():
        delta=actor(h,g)-parent(h,g)
        assert delta[:,[1,7]].abs().max()>0
        delta[:,[1,7]]=0
        assert not delta.any()


def compare_starts(parent,trial):
    assert len(trial)==len(parent)
    for a,b in zip(parent,trial,strict=True):
        assert all(a[k]==b[k] for k in ('seed','offset_xy','yaw_deg'))
    return dict(n=len(parent),parent=sum(x['route_success'] for x in parent),candidate=sum(x['route_success'] for x in trial),
                only_parent=[x['seed'] for x,y in zip(parent,trial) if x['route_success'] and not y['route_success']],
                only_candidate=[y['seed'] for x,y in zip(parent,trial) if y['route_success'] and not x['route_success']],
                parent_xy_cm=100*mean(r['root_xy_rmse_m'] for r in parent if r['route_success']),
                candidate_xy_cm=100*mean(r['root_xy_rmse_m'] for r in trial if r['route_success']))


def main():
    lock=read(OUT/'lock.json');validate_actor(lock)
    candidates=read(OUT/'five/five.json');parents=read(BASE/'five.json')
    devdir=directory(lock['gain'],lock['phase'],lock['preview'],lock['radius'],lock['horizon'])
    assert len(candidates)==5 and all(r['reference_id']==parents[k]['reference_id'] for k,r in candidates.items())
    for case in DEV:
        with np.load(OUT/'five'/f'{case}.npz') as final,np.load(devdir/f'{case}.npz') as dev:
            assert np.array_equal(final['state'],dev['state']) and np.array_equal(final['actions'],dev['actions'])
    official=read(OUT/'course/evaluation.json')
    archive=PRIOR/'final/selected'
    prior_official=read(archive/'course/evaluation.json')
    assert len(official['episodes'])==40
    assert official['checkpoint']['checkpoint_sha256']==lock['sha256']
    assert prior_official['checkpoint']['checkpoint_sha256']==PARENT_SHA
    for x,y in zip(prior_official['episodes'],official['episodes'],strict=True):
        assert x['initial_conditions']==y['initial_conditions'] and x['seed']==y['seed'] and y.get('status')!='invalid'
    extra=read(archive/'independent-24.json')
    assert extra['sha256']==PARENT_SHA and len(extra['rows'])==24
    independent=compare_starts(extra['rows'],read(OUT/'independent24/rows.json'))
    pose={n:motion(d) for n,d in [('parent',BASE),('candidate',OUT/'five')]}
    sys.path.insert(0,str(ROOT/'experiments/torso-jitter'))
    from evaluate import rate_stats
    for name,folder in [('parent',BASE),('candidate',OUT/'five')]:
        for case in ROUTES:
            with np.load(folder/f'{case}.npz') as v:
                pose[name][case]['hf_rate_error_deg_s']=rate_stats(v['state'][:,:29],v['ref'])
    guard=read(PRIOR/'posture-protocol.json')
    fixed_pass=bool(source_acceptance(candidates,read(COURSE_ROOT/'pole_task/config.json')) and all(r['success'] for r in candidates.values()))
    guarded=bool(posture_rank({k:candidates[k] for k in DEV},[],guard['baseline'],guard['guard'])[0])
    row=dict(lock=lock,official=official['overall'],course_score=official['task_score_out_of_15'],
             independent=independent,motion=pose,fixed_pass=fixed_pass,prior_posture_guard=guarded,
             fresh={},comparison={})
    for name,rows in [('parent',parents),('candidate',candidates)]:
        row['comparison'][name]=dict(mean_loaded_slip=mean(r['foot_slip_mean_m_s'] for r in rows.values()),
            mean_slip_fraction=mean(r['foot_slip_fraction'] for r in rows.values()),
            mean_torso_roll_rmse=mean(r['gait']['torso_roll_error_rms_deg'] for r in rows.values()),
            left_steps=rows['left_turn']['steps'],per_case_xy_cm={k:100*v['root_xy_rmse_m'] for k,v in rows.items()})
    for case in ('nominal-01','left_turn','right_turn'):
        d=OUT/'fresh-starts'
        row['fresh'][case]=compare_starts(read(d/'parent'/case/'rows.json'),read(d/'locked'/case/'rows.json'))
    probes={k:read(devdir/f'{k}.json') for k in ('dev8','dev16')}
    for k,rows in probes.items():
        assert [r['seed'] for r in rows]==list(SEEDS[k]) and all(r['route_success'] for r in rows)
    row['dev_probe']={k:len(rows) for k,rows in probes.items()}
    row['course_score_parent']=prior_official['task_score_out_of_15']
    row['surface_test_conditions']='MuJoCo, nominal registered physics, originating cal125 model unchanged'
    row['acceptance']=bool(fixed_pass and guarded and candidates['left_turn']['steps']==298 and official['overall']['successes']==40 and independent['candidate']==24 and max(pose['candidate'][c]['highpass4_rms'][0]/pose['parent'][c]['highpass4_rms'][0] for c in ROUTES)<1)
    if row['acceptance']:
        payload=torch.load(OUT/'candidate.pt',weights_only=True,map_location='cpu')
        atomic_json(OUT/'config.json',payload['config'])
        atomic_json(OUT/'identity.json',payload['identity'])
    atomic_json(OUT/'results.json',row)
    print(row['acceptance'],row['comparison'],row['fresh'])


if __name__=='__main__':main()

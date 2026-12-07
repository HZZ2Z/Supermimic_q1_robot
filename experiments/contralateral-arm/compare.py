"""Fit one shared shoulder gain in closed-loop MuJoCo, then validate locked weights."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from pole_task import COURSE_ROOT, ROOT
from pole_task.inference import load_pole_actor
from pole_task.source_playback import load_course_bundle
from pole_task.source_runtime import run_source_episode
from pole_task.source_training import atomic_json, digest, source_acceptance
from pole_task.foot_contact import foot_slip_passes
from gait import gait_metrics, posture_rank
from start_offset import evaluate_starts
from supermimic.checkpoint import atomic_save

PARENT = ROOT / 'logs/r90-no-warmup/posture-cal125/best.pt'
PRIOR = ROOT / 'outputs/pose-optimization-1205'
OUT = ROOT / 'outputs/arm-coordination-1205'
DEV = ('nominal-01', 'straight', 'left_turn', 'right_turn')
GAINS = (0., .06, .12, .20, .30, .42)
CHECKPOINT = OUT / 'candidate.pt'
SEEDS = {'dev8': range(72401,72409), 'dev16': range(384005,384021),
         'independent24': range(504001,504025)}


def coordination(q, ref):
    # Quantify whether both arms swing with the opposite thigh. Subtract the
    # reference relationship frame by frame; mere increases in amplitude get no reward.
    q, ref = q[25:], ref[25:len(q)]
    if len(q) < 10:
        return {}
    actual_arm = q[:, [21, 25]]
    reference_arm = ref[:, [21, 25]]
    actual_hip = q[:, [13, 7]]
    reference_hip = ref[:, [13, 7]]
    def centered(x):
        return x - x.mean(axis=0)
    slope = (centered(reference_hip)*centered(reference_arm)).sum(0) / (centered(reference_hip)**2).sum(0)
    residual = centered(actual_arm-reference_arm) - slope * centered(actual_hip-reference_hip)
    def correlations(arm, hip):
        return [float(np.corrcoef(arm[:,i], hip[:,i])[0,1]) for i in range(2)]
    return dict(pair_rmse_deg=float(np.rad2deg(np.sqrt(np.mean(residual**2)))),
                actual_r=correlations(actual_arm, actual_hip), reference_r=correlations(reference_arm, reference_hip),
                pitch_rmse_deg=float(np.rad2deg(np.sqrt(np.mean((actual_arm-reference_arm)**2)))))


def run_cases(actor, bundle, case_ids, directory, *, record=False):
    robot, motions, cases, cfg = bundle
    rows = {}
    for index, name in enumerate(case_ids):
        case = cases[name]
        clip = next(i for i,c in enumerate(motions.cases) if c.identity == case.identity)
        ep = run_source_episode(actor, robot, motions, case, clip, directory/f'{name}.xml',
                                start_frame=0, seed=20261103+index)
        row = ep.result
        row['success'] = bool(row['route_success'] and foot_slip_passes(row,cfg))
        row.update(gait_metrics(ep,robot))
        row['coordination'] = coordination(ep.states[:,:29], case.qpos)
        if record:
            np.savez_compressed(directory/f'{name}.npz',state=ep.states,ref=case.qpos,actions=ep.actions)
        rows[name] = row
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('fit','replay-dev','dev8','dev16','lock','five','independent24'))
    parser.add_argument('--gain',type=float)
    parser.add_argument('--mode',choices=('position','phase'),default='position')
    a=parser.parse_args()
    torch.set_num_threads(1)
    assert digest(PARENT) == '7aade30cc808f412247b17c3388ee96003cf3034d64736db778ed99efb776635'
    protocol=json.loads((PRIOR/'posture-protocol.json').read_text())
    gains=GAINS if a.stage=='fit' and a.gain is None else [a.gain or 0.]
    if a.stage=='fit' and a.gain is None and a.mode=='phase':
        gains=(.10,.25,.50,.75,1.)
    for gain in gains:
        d=OUT/(('phase-' if a.mode=='phase' else '')+f'g{gain:.2f}')
        d.mkdir(parents=True,exist_ok=True)
        use_locked = bool(gain) and a.stage in ('five','independent24')
        if use_locked:
            lock=json.loads((OUT/'lock.json').read_text())
            assert (lock['gain'],lock['mode'],lock['sha256'])==(gain,a.mode,digest(CHECKPOINT))
        actor,_=load_pole_actor(CHECKPOINT if use_locked else PARENT, 'cpu')
        if gain and a.stage not in ('five','independent24'):
            actor.enable_contralateral_feedback(gain,a.mode)
        if a.stage=='lock':
            assert gain and not CHECKPOINT.exists()
            rows=json.loads((d/'fit.json').read_text())
            base=json.loads((OUT/'g0.00/fit.json').read_text())
            def mean_pair(reports):
                return np.mean([row['coordination']['pair_rmse_deg'] for row in reports.values()])
            assert mean_pair(rows)<mean_pair(base) and rows['left_turn']['steps']==298
            counts={}
            for key in ('dev8','dev16'):
                starts=json.loads((d/f'{key}.json').read_text())
                assert [r['seed'] for r in starts]==list(SEEDS[key])
                counts[key]=sum(r['route_success'] for r in starts)
            assert posture_rank(rows,[],protocol['baseline'],protocol['guard'])[0]
            qualified=all(counts[key]==len(SEEDS[key]) for key in counts)
            assert qualified
            payload=torch.load(PARENT,map_location='cpu',weights_only=True)
            payload['actor']=actor.state_dict()
            payload['config'].update(contralateral_gain=gain,contralateral_mode=a.mode)
            payload['identity'].update(parent=str(PARENT),parent_sha256=digest(PARENT),contralateral_gain=gain)
            atomic_save(payload,CHECKPOINT)
            saved,_=load_pole_actor(CHECKPOINT,'cpu')
            assert all(torch.equal(v,saved.state_dict()[k]) for k,v in actor.state_dict().items())
            atomic_json(OUT/'lock.json',dict(gain=gain,mode=a.mode,development_qualified=qualified,development_counts=counts,parent_sha256=digest(PARENT),sha256=digest(CHECKPOINT)))
            continue
        bundle=load_course_bundle(COURSE_ROOT/'pole_task/config.json',d/'refs',cache_dir=d/'cache')
        if a.stage in ('fit','replay-dev','five'):
            cases=(*DEV,'eval-01') if a.stage=='five' else DEV
            rows=run_cases(actor,bundle,cases,d,record=a.stage!='fit')
            atomic_json(d/f'{a.stage}.json',rows)
            print(a.stage,gain, [r['steps'] for r in rows.values()],
                  [round(r['coordination'].get('pair_rmse_deg',999),3) for r in rows.values()],
                  posture_rank({k:rows[k] for k in DEV},[],protocol['baseline'],protocol['guard'])[0],
                  source_acceptance(rows,bundle[3]) if a.stage=='five' else '',flush=True)
        else:
            robot,motions,cases,_=bundle
            rows=evaluate_starts(actor,robot,motions,cases['nominal-01'],d/'jitter.xml',seeds=SEEDS[a.stage])
            atomic_json(d/f'{a.stage}.json',rows)
            print(a.stage,gain,sum(r['route_success'] for r in rows),'/',len(rows),flush=True)


if __name__=='__main__':
    main()

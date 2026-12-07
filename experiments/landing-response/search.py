"""Unchanged 0.125 actor with a causal low-pass on the two hip-roll commands."""
import argparse
import json
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from diagnose import BASE, OUT, ROOT, PARENT, COURSE_ROOT, load_course_bundle, atomic_json, digest
from pole_task.inference import load_pole_actor
from pole_task.source_training import source_acceptance
from compare import DEV,SEEDS,PRIOR,run_cases,evaluate_starts
from gait import posture_rank
from supermimic.checkpoint import atomic_save
sys.path.insert(0,str(ROOT/'experiments/pelvis-counterroll'))
from motion import trace,metrics

ROUTES=('straight','nominal-01')
PARENT_SHA='7aade30cc808f412247b17c3388ee96003cf3034d64736db778ed99efb776635'
def read(p):
    return json.loads(p.read_text())


def motion(d):
    result={}
    for case in ROUTES:
        with np.load(d/f'{case}.npz') as t:
            q=t['state'][:,:29]
            if len(q)<=60:
                return {}
            m=mj.MjModel.from_xml_path(str(d/f'{case}.xml'))
            result[case]=metrics(trace(q,t['ref'],m))
    return result


def bundle(d):
    return load_course_bundle(COURSE_ROOT/'pole_task/config.json',d/'refs',cache_dir=d/'cache')


def directory(gain,phase,preview=False,radius=None,horizon=None):
    if preview:
        return OUT/(f'preview-{gain:g}' + (f'-radius-{radius:g}' if radius else '') + (f'-horizon-{horizon:g}' if horizon is not None else ''))
    name=f'mix-{gain:g}' if phase is None else f'lead-{phase:g}-mix-{gain:g}'
    return OUT/name


def configured(gain,phase,preview,radius,horizon):
    actor,_=load_pole_actor(OUT/'learned.pt' if preview else PARENT,'cpu')
    if preview:
        actor.hip_preview_gain.fill_(gain)
        if horizon is not None:
            actor.register_buffer("hip_preview_horizon",torch.tensor(float(horizon)))
        if radius:
            actor.register_buffer("hip_preview_radius",torch.tensor(float(radius)))
    else:
        actor.enable_hip_roll_smoothing(gain,phase)
    return actor


def fit(gain,phase,preview,radius,horizon):
    d=directory(gain,phase,preview,radius,horizon)
    d.mkdir(exist_ok=True)
    actor=configured(gain,phase,preview,radius,horizon)
    data=bundle(d)
    rows=run_cases(actor,data,DEV,d,record=True)
    measures=motion(d)
    base=read(OUT/'parent-motion.json')
    ratio=[measures[k]['highpass4_rms'][0]/base[k]['highpass4_rms'][0] for k in ROUTES] if measures else [100,100]
    guard=read(PRIOR/'posture-protocol.json')
    gate=bool(posture_rank(rows,[],guard['baseline'],guard['guard'])[0])
    rec=dict(gain=gain,phase=phase,preview=preview,radius=radius,horizon=horizon,complete=all(v['success'] for v in rows.values()),guard=gate,ratio=ratio,motion=measures,rows=rows)
    atomic_json(d/'screen.json',rec)
    print(gain,gate,[r['steps'] for r in rows.values()],ratio,flush=True)


def main():
    torch.set_num_threads(1)
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['base','fit','starts','lock','five','independent24'])
    p.add_argument('gain',type=float,nargs='*')
    p.add_argument('--phase',type=float)
    p.add_argument('--preview',action='store_true')
    p.add_argument('--radius',type=float)
    p.add_argument('--horizon',type=float)
    p.add_argument('--final-name',default=None)
    a=p.parse_args()
    target=OUT if a.final_name is None else OUT/'finalists'/a.final_name
    assert digest(PARENT)==PARENT_SHA
    if a.stage=='base':
        atomic_json(OUT/'parent-motion.json',motion(BASE))
    elif a.stage=='fit':
        for g in a.gain:
            fit(g,a.phase,a.preview,a.radius,a.horizon)
    elif a.stage=='starts':
        for g in a.gain:
            d=directory(g,a.phase,a.preview,a.radius,a.horizon)
            actor=configured(g,a.phase,a.preview,a.radius,a.horizon)
            data=bundle(d)
            for name in ('dev8','dev16'):
                dest=d/f'{name}.json'
                starts=read(dest) if dest.exists() else []
                seeds=list(SEEDS[name])
                assert [r['seed'] for r in starts]==seeds[:len(starts)]
                for seed in seeds[len(starts):]:
                    starts.extend(evaluate_starts(actor,*data[:2],data[2]['nominal-01'],d/'offset.xml',seeds=[seed]))
                    atomic_json(dest,starts)
                print(g,name,sum(x['route_success'] for x in starts),flush=True)
                if not all(x['route_success'] for x in starts):
                    break
    elif a.stage=='lock':
        g,=a.gain
        d=directory(g,a.phase,a.preview,a.radius,a.horizon)
        row=read(d/'screen.json')
        assert row['guard'] and max(row['ratio'])<1
        for group in ('dev8','dev16'):
            tested=read(d/f'{group}.json')
            assert [x['seed'] for x in tested]==list(SEEDS[group]) and all(x['route_success'] for x in tested)
        target.mkdir(exist_ok=True,parents=True)
        assert not (target/'candidate.pt').exists()
        actor=configured(g,a.phase,a.preview,a.radius,a.horizon)
        blob=torch.load(OUT/'learned.pt' if a.preview else PARENT,weights_only=True,map_location='cpu')
        key='hip_preview_gain' if a.preview else 'hip_roll_mix'
        blob['config'][key]=g
        if a.horizon is not None:
            blob['config']['hip_preview_horizon']=a.horizon
        if a.radius:
            blob['config']['hip_preview_radius']=a.radius
        if a.phase is not None:
            blob['config']['hip_roll_left_lead']=a.phase
        blob['identity'].update(parent=str(PARENT),parent_sha256=PARENT_SHA,**{key:g})
        blob['actor']=actor.state_dict()
        atomic_save(blob,target/'candidate.pt')
        atomic_json(target/'lock.json',dict(gain=g,phase=a.phase,preview=a.preview,radius=a.radius,horizon=a.horizon,sha256=digest(target/'candidate.pt'),parent_sha256=PARENT_SHA))
    else:
        assert digest(target/'candidate.pt')==read(target/'lock.json')['sha256']
        actor,_=load_pole_actor(target/'candidate.pt','cpu')
        d=target/a.stage;d.mkdir(exist_ok=True)
        data=bundle(d)
        if a.stage=='five':
            rows=run_cases(actor,data,(*DEV,'eval-01'),d,record=True)
            atomic_json(d/'five.json',rows)
            print(source_acceptance(rows,data[3]),[r['steps'] for r in rows.values()])
        else:
            rows=evaluate_starts(actor,*data[:2],data[2]['nominal-01'],d/'starts.xml',seeds=SEEDS[a.stage])
            atomic_json(d/'rows.json',rows)
            print(sum(r['route_success'] for r in rows))


if __name__=='__main__':
    main()

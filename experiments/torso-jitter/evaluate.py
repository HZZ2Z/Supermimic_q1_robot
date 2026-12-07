"""Compare matched continuations on development, then test one locked policy."""
import json
import shutil
import sys
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt
from pole_task import ROOT, COURSE_ROOT
from pole_task.inference import load_pole_actor
from pole_task.source_playback import load_course_bundle
from pole_task.source_training import atomic_json, digest, source_acceptance
from gait import posture_rank
from highfreq import torso_roll

sys.path.insert(0,str(ROOT/'experiments/contralateral-arm'))
from compare import DEV, SEEDS, PARENT, PRIOR, run_cases, evaluate_starts
sys.path.insert(0,str(ROOT/'experiments/pelvis-counterroll'))
from motion import trace,metrics,BASE

OUT=ROOT/'outputs/torso-jitter-1205'
ROUTES=('straight','nominal-01')
WEIGHTS=('0','.03','.10','.30')
UPDATES=(16,32,48)
PARENT_SHA='7aade30cc808f412247b17c3388ee96003cf3034d64736db778ed99efb776635'


def read(p):
    return json.loads(p.read_text())


def bundle(path):
    return load_course_bundle(COURSE_ROOT/'pole_task/config.json',path/'refs',cache_dir=path/'cache')


def rate_stats(q,ref):
    # Independent offline metric. Symmetric filtering, both ends excluded.
    def hp(x):
        return sosfiltfilt(butter(4,4,fs=50,btype='highpass',output='sos'),x)[25:-25]
    if len(q)<60:
        return None
    actual=np.rad2deg(np.unwrap(torso_roll(q.astype(float))))
    target=np.rad2deg(np.unwrap(torso_roll(ref[:len(q)].astype(float))))
    error_rate=hp(np.diff(actual-target)*50)
    return float(np.sqrt(np.mean(error_rate**2)))


def path_for(w,u):
    return OUT/f'w{w}'/f'checkpoint-{u:06d}.pt'


def screen(weight,update):
    d=OUT/'development'/f'w{weight}-{update}'
    d.mkdir(parents=True,exist_ok=True)
    ck=path_for(weight,update)
    actor,identity=load_pole_actor(ck,'cpu')
    assert identity['parent_sha256']==digest(PARENT)==PARENT_SHA
    data=bundle(d)
    rows=run_cases(actor,data,DEV,d,record=True)
    guard=read(PRIOR/'posture-protocol.json')
    full=all(r['success'] for r in rows.values()) and rows['left_turn']['steps']==298
    guarded=bool(posture_rank(rows,[],guard['baseline'],guard['guard'])[0])
    rates=[]
    for case in ROUTES:
        with np.load(d/f'{case}.npz') as tr:
            rates.append(rate_stats(tr['state'][:,:29],tr['ref']))
    atomic_json(d/'screen.json',dict(weight=weight,update=update,sha256=digest(ck),rates=rates,full=full,guard=guarded,rows=rows))
    print('screen',weight,update,full,guarded,rates,flush=True)


def lock():
    assert not (OUT/'lock.json').exists()
    parent=[]
    for c in ROUTES:
        with np.load(BASE/f'{c}.npz') as t:
            parent.append(rate_stats(t['state'][:,:29],t['ref']))
    options=[]
    for u in UPDATES:
        control=read(OUT/'development'/f'w0-{u}'/'screen.json')
        for w in WEIGHTS[1:]:
            r=read(OUT/'development'/f'w{w}-{u}'/'screen.json')
            valid=all(v is not None for v in r['rates'])
            ratio=np.asarray(r['rates'])/parent if valid else [1e6,1e6]
            better_parent=bool(max(ratio)<1)
            control_routes=all(control['rows'][k]['route_success'] for k in ROUTES)
            better_control=bool(valid and control_routes and all(x<y for x,y in zip(r['rates'],control['rates'])))
            options.append({k:v for k,v in r.items() if k!='rows'} | dict(score=float(np.mean(ratio)),better_parent=better_parent,better_control=better_control))
    options.sort(key=lambda r:(not r['full'],not r['guard'],not r['better_parent'],not r['better_control'],r['score']))
    atomic_json(OUT/'ranking.json',options)
    data=bundle(OUT/'selection')
    tested=[]
    for r in options:
        qualified=r['full'] and r['guard'] and r['better_parent'] and r['better_control']
        if tested and not qualified:
            break
        actor,_=load_pole_actor(path_for(r['weight'],r['update']),'cpu')
        d=OUT/'development'/f"w{r['weight']}-{r['update']}"
        counts=[]
        for name in ('dev8','dev16'):
            starts=evaluate_starts(actor,*data[:2],data[2]['nominal-01'],d/'offset.xml',seeds=SEEDS[name])
            counts.append(sum(x['route_success'] for x in starts))
            atomic_json(d/f'{name}.json',starts)
        tested.append(r | dict(qualifies=qualified,counts=counts))
        print('probe',r['weight'],r['update'],counts,flush=True)
        if counts==[8,16]:
            break
    choice=max(tested,key=lambda r:(r['qualifies'],sum(r['counts']),-r['score']))
    ck=path_for(choice['weight'],choice['update'])
    shutil.copyfile(ck,OUT/'candidate.pt')
    assert digest(OUT/'candidate.pt')==choice['sha256']
    atomic_json(OUT/'lock.json',choice | dict(parent_rates=parent,parent_sha256=PARENT_SHA,control_sha256=digest(path_for('0',choice['update']))))


def final(stage):
    pick=read(OUT/'lock.json')
    assert pick['sha256']==digest(OUT/'candidate.pt')
    actor,_=load_pole_actor(OUT/'candidate.pt','cpu')
    d=OUT/stage
    d.mkdir(exist_ok=True)
    data=bundle(d)
    if stage=='five':
        rows=run_cases(actor,data,(*DEV,'eval-01'),d,record=True)
        atomic_json(d/'five.json',rows)
        print('five',source_acceptance(rows,data[3]),[r['steps'] for r in rows.values()])
    else:
        starts=evaluate_starts(actor,*data[:2],data[2]['nominal-01'],d/'starts.xml',seeds=SEEDS['independent24'])
        atomic_json(d/'rows.json',starts)
        print('independent',sum(r['route_success'] for r in starts))


if __name__=='__main__':
    torch.set_num_threads(1)
    if sys.argv[1]=='screen':
        screen(sys.argv[2],int(sys.argv[3]))
    elif sys.argv[1]=='lock':
        lock()
    else:
        assert sys.argv[1] in ('five','independent24')
        final(sys.argv[1])

"""Fit an initial reference translation and heading schedule on student training starts."""
from pathlib import Path

import numpy as np
import torch

from rank import score
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,bundle,digest,measure,run_cases
from search import read
from start_alignment import RegisteredStart
from startup_yaw import StartupHeading
from turn_starts import paired_turns


def main():
    torch.set_num_threads(1)
    d=OUT/'registration-search-r63';d.mkdir(exist_ok=True);data=bundle(d)
    src=OUT/'coronal-cross-r45/10100.pt'
    bank=OUT/'right-recovery-r56-805101-40/origins.json'
    runs=read(bank)['runs'];hard=[r for r in runs if not r['success']]
    worst=[r['seed'] for r in sorted(hard,key=lambda r:r['steps'])[:2]]
    others=[r['seed'] for r in hard if r['seed'] not in worst]
    matched=np.random.default_rng(512161).choice([r['seed'] for r in runs if r['success']],len(hard),replace=False).tolist()
    train=worst+others+matched
    assert len(set(train))==len(train)
    key=dict(source=digest(src),training_sha256=digest(bank),screening=worst,training=train,script=digest(Path(__file__)))
    path=d/'search.json';record=read(path) if path.exists() else dict(key=key,trials={})
    assert record['key']==key
    base=NaturalActor(data,True).eval();base.load_head(torch.load(src,weights_only=True))
    def actor_for(r):
        actor=StartupHeading(base,r['yaw_hold'],10,0.,r['yaw_gain']) if r['yaw_hold'] else base
        return RegisteredStart(actor,r['registration_frames'],r['fraction']).eval()
    def evaluate(r,seeds):
        actor=actor_for(r)
        for seed in seeds:
            if str(seed) in r['rows']:continue
            row=paired_turns(actor,data,d,'right_turn',seed,1)[0]
            r['rows'][str(seed)]={k:row[k] for k in ('steps','completed','fall','collision','slip')}
            atomic_json(path,record)
    def quality(r,seeds):
        rows=[r['rows'][str(s)] for s in seeds]
        return sum(v['completed'] for v in rows),sum(v['steps'] for v in rows)
    for duration in (25,50,100):
        for fraction,hold,gain in [(1.,0,0.),(.5,0,0.),(1.,25,.5),(1.,45,1.)]:
            name=f't{duration}-f{fraction:g}-h{hold}-g{gain:g}'
            r=record['trials'].setdefault(name,dict(name=name,registration_frames=duration,fraction=fraction,yaw_hold=hold,yaw_gain=gain,rows={}))
            evaluate(r,worst)
            print(name,quality(r,worst),flush=True)
    ranked=sorted(record['trials'].values(),key=lambda r:quality(r,worst),reverse=True)
    cutoff=quality(ranked[3],worst)
    finalists=[r for r in ranked if quality(r,worst)>=cutoff]
    for r in finalists:
        evaluate(r,train)
        if 'fixed' not in r:
            out=d/r['name'];out.mkdir(exist_ok=True)
            rows=run_cases(actor_for(r),data,DEV,out,record=True)
            atomic_json(out/'rows.json',rows);atomic_json(out/'metrics.json',{k:measure(out,k) for k in DEV})
            r['fixed']=score(out);atomic_json(path,record)
        print(r['name'],quality(r,train),r['fixed']['slip'],flush=True)
    valid=[r for r in finalists if r['fixed']['historical'] and r['fixed']['form']]
    winner=max(valid,key=lambda r:(*quality(r,train),-r['fixed']['slip'])) if valid else None
    record['selected']=winner['name'] if winner else None
    atomic_json(path,record)


if __name__=='__main__':
    main()

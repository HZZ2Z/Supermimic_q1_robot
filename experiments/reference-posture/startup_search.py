"""Fit early guidance by complete right-turn outcomes on separate training seeds."""
from pathlib import Path
import numpy as np
import torch

from rank import score
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,bundle,digest,measure,run_cases
from search import read
from startup_yaw import StartupHeading
from turn_starts import paired_turns


def main():
    d=OUT/'startup-search-r61';d.mkdir(exist_ok=True)
    origins=OUT/'right-recovery-r56-805101-40/origins.json'
    runs=read(origins)['runs']
    hard=[r['seed'] for r in runs if not r['success']]
    clean=np.random.default_rng(512161).choice([r['seed'] for r in runs if r['success']],len(hard),replace=False).tolist()
    assert hard and set(hard).isdisjoint(clean)
    src=OUT/'coronal-cross-r45/10100.pt'
    torch.set_num_threads(1);data=bundle(d)
    parent=NaturalActor(data,True).eval();parent.load_head(torch.load(src,weights_only=True))
    key=dict(parent=digest(src),starts=digest(origins),script=digest(Path(__file__)),hard=hard,clean=clean)
    log=d/'search.json';record=read(log) if log.exists() else dict(key=key,trials={})
    assert record['key']==key
    def test(gain,hold,seeds):
        name=f'g{gain:g}-h{hold}'
        r=record['trials'].setdefault(name,dict(gain=gain,hold=hold,fade=10,rows={}))
        actor=StartupHeading(parent,hold,10,0.,gain).eval()
        for seed in seeds:
            if str(seed) in r['rows']:continue
            row=paired_turns(actor,data,d,'right_turn',seed,1)[0]
            r['rows'][str(seed)]={k:row[k] for k in ('steps','completed','fall','collision','slip')}
            atomic_json(log,record)
        return r
    def key_for(r,seeds):
        rows=[r['rows'][str(i)] for i in seeds]
        return sum(row['completed'] for row in rows),sum(row['steps'] for row in rows)
    for gain in (.5,1.,1.5):
        for hold in (15,25,45):
            row=test(gain,hold,hard)
            print(gain,hold,key_for(row,hard),flush=True)
    shortlist=sorted(record['trials'].values(),key=lambda r:key_for(r,hard),reverse=True)[:4]
    for r in shortlist:
        test(r['gain'],r['hold'],clean)
        path=d/f"g{r['gain']:g}-h{r['hold']}";path.mkdir(exist_ok=True)
        if 'fixed' not in r:
            actor=StartupHeading(parent,r['hold'],10,0.,r['gain']).eval()
            rows=run_cases(actor,data,DEV,path,record=True)
            atomic_json(path/'rows.json',rows);atomic_json(path/'metrics.json',{k:measure(path,k) for k in DEV})
            r['fixed']=score(path)
            r['head_fast']={k:read(path/'metrics.json')[k]['head_fast_deg'] for k in ('nominal-01','straight')}
            atomic_json(log,record)
    eligible=[r for r in shortlist if r['fixed']['form'] and r['fixed']['historical']]
    if eligible:
        winner=max(eligible,key=lambda r:(*key_for(r,hard+clean),-r['fixed']['slip']))
        record['selected']=dict(initial=winner['gain'],hold=winner['hold'],fade=10,floor=0.,
                                training_completed=key_for(winner,hard+clean)[0],training_count=len(hard+clean))
    else:
        record['selected']=None
    atomic_json(log,record);print(record['selected'],flush=True)


if __name__=='__main__':
    main()

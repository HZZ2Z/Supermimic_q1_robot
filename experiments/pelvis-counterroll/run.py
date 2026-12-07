"""Closed-loop single-gain fit and locked evaluation from the original cal125 actor."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from pole_task import COURSE_ROOT, ROOT
from pole_task.inference import load_pole_actor
from pole_task.source_playback import load_course_bundle
from pole_task.source_training import atomic_json, digest, source_acceptance
from supermimic.checkpoint import atomic_save
from gait import posture_rank

sys.path.insert(0, str(ROOT/'experiments/contralateral-arm'))
from compare import DEV, PARENT, PRIOR, SEEDS, run_cases, evaluate_starts

OUT = ROOT/'outputs/pelvis-counterroll-1205'
OLD = ROOT/'outputs/arm-coordination-1205/g0.00'
GAINS = (.01,.025,.05,.075,.10,.125,.15,.20)
CASES = ('straight','nominal-01')
PARENT_HASH = '7aade30cc808f412247b17c3388ee96003cf3034d64736db778ed99efb776635'


def read(path):
    return json.loads(path.read_text())


def main(stage):
    torch.set_num_threads(1)
    assert digest(PARENT)==PARENT_HASH
    guard=read(PRIOR/'posture-protocol.json')
    base=read(OLD/'fit.json')
    def bundle(directory):
        return load_course_bundle(COURSE_ROOT/'pole_task/config.json',directory/'refs',cache_dir=directory/'cache')
    def actor_for(gain):
        actor,_=load_pole_actor(PARENT,'cpu')
        actor.enable_pelvis_counterroll(gain)
        return actor
    ckpt=OUT/'candidate.pt'
    if stage in ('fit','refine'):
        assert not (OUT/'lock.json').exists()
        data=bundle(OUT)
        ranking=[] if stage=='fit' else read(OUT/'ranking.json')
        for gain in (GAINS if stage=='fit' else (.003,.005,.015,.035,.065,.175)):
            d=OUT/f'g{gain:.3f}'
            d.mkdir(exist_ok=True)
            actor=actor_for(gain)
            rows=run_cases(actor,data,DEV,d,record=True)
            atomic_json(d/'fit.json',rows)
            ratio=[rows[k]['gait']['actual_torso_roll_span_deg']/base[k]['gait']['actual_torso_roll_span_deg'] for k in CASES if rows[k]['gait']]
            passed=bool(posture_rank(rows,[],guard['baseline'],guard['guard'])[0])
            complete=all(r['success'] for r in rows.values()) and rows['left_turn']['steps']==298
            score=float(np.mean(ratio)) if len(ratio)==2 else 100.
            ranking.append(dict(gain=gain,full=complete,guard=passed,both=len(ratio)==2 and max(ratio)<1,score=score))
            print(gain, [v['steps'] for v in rows.values()],ratio,passed,flush=True)
        ranking.sort(key=lambda r:(not r['full'],not r['guard'],not r['both'],r['score']))
        atomic_json(OUT/'ranking.json',ranking)
        return
    if stage=='select':
        assert not ckpt.exists()
        data=bundle(OUT)
        ranking=read(OUT/'ranking.json')
        if not any(r['guard'] and r['full'] and r['both'] for r in ranking):
            main('refine')
        tested=[]
        for rank in read(OUT/'ranking.json'):
            if tested and not (rank['full'] and rank['guard'] and rank['both']):
                break
            g=rank['gain']
            actor=actor_for(g)
            d=OUT/f'g{g:.3f}'
            counts=[]
            for group in ('dev8','dev16'):
                rows=evaluate_starts(actor,*data[:2],data[2]['nominal-01'],d/'offset.xml',seeds=SEEDS[group])
                atomic_json(d/f'{group}.json',rows)
                counts.append(sum(r['route_success'] for r in rows))
                print(g,group,counts[-1],flush=True)
            tested.append((counts,rank))
            if counts==[8,16]:
                break
        counts,rank=max(tested,key=lambda pair:(pair[1]['full'] and pair[1]['guard'] and pair[1]['both'],sum(pair[0]),-pair[1]['score']))
        g=rank['gain']
        actor=actor_for(g)
        saved=torch.load(PARENT,map_location='cpu',weights_only=True)
        saved['actor']=actor.state_dict()
        saved['config']['pelvis_counterroll_gain']=g
        saved['identity'].update(parent=str(PARENT),parent_sha256=PARENT_HASH,pelvis_counterroll_gain=g)
        atomic_save(saved,ckpt)
        loaded,_=load_pole_actor(ckpt,'cpu')
        assert all(torch.equal(v,loaded.state_dict()[k]) for k,v in actor.state_dict().items())
        atomic_json(OUT/'lock.json',dict(**rank,development_counts=counts,sha256=digest(ckpt),parent_sha256=PARENT_HASH))
        return
    lock=read(OUT/'lock.json')
    assert digest(ckpt)==lock['sha256']
    actor,_=load_pole_actor(ckpt,'cpu')
    d=OUT/stage
    d.mkdir(exist_ok=True)
    data=bundle(d)
    if stage=='five':
        rows=run_cases(actor,data,(*DEV,'eval-01'),d,record=True)
        atomic_json(d/'five.json',rows)
        print('five',source_acceptance(rows,data[3]),[r['steps'] for r in rows.values()])
    else:
        rows=evaluate_starts(actor,*data[:2],data[2]['nominal-01'],d/'starts.xml',seeds=SEEDS['independent24'])
        atomic_json(d/'rows.json',rows)
        print(sum(r['route_success'] for r in rows),'/',len(rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('fit','select','five','independent24'))
    main(parser.parse_args().stage)

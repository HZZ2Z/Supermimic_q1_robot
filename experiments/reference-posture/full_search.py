"""Select small policy changes against uninterrupted training routes."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from project_head import head_directions, merged
from rank import score
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,bundle,digest,measure,run_cases
from search import read
from start_height import measures
from supermimic.checkpoint import atomic_save


def main():
    torch.set_num_threads(1)
    d=OUT/'full-route-search-r49';d.mkdir(exist_ok=True)
    source=OUT/'coronal-cross-r45/10100.pt'
    donor=OUT/'coronal-search-r42/100.pt'
    blob=torch.load(source,weights_only=True)
    alternative=torch.load(donor,weights_only=True)['coronal_weights']
    dw,db,pairs,hashes=head_directions(blob)
    data=bundle(d);actor=NaturalActor(data,True).eval()
    def state(co):
        updated=merged(blob,dw,db,co[:4])
        updated['coronal_weights']=torch.lerp(blob['coronal_weights'],alternative,float(co[4]))
        return updated
    key=dict(source=digest(source),donor=digest(donor),directions=hashes,script=digest(Path(__file__)))
    log=d/'search.json'
    record=read(log) if log.exists() else dict(key=key,pairs=pairs,trials={})
    assert record['key']==key
    trials=record['trials']
    with TemporaryDirectory(dir=d) as tmp:
        tmp=Path(tmp)
        def evaluate(co):
            co=np.round(co,6)
            label=','.join(f'{x:.6f}' for x in co)
            if label in trials:
                return trials[label]
            actor.load_head(state(co))
            rows=run_cases(actor,data,DEV,tmp,record=True)
            atomic_json(tmp/'rows.json',rows)
            m={k:measure(tmp,k) for k in DEV}
            atomic_json(tmp/'metrics.json',m)
            fixed=score(tmp)
            values={}
            for k in ('straight','nominal-01'):
                with np.load(tmp/f'{k}.npz') as f:
                    if not np.any(co):
                        with np.load(source.parent/'eval-10100'/f'{k}.npz') as original:
                            np.testing.assert_array_equal(f['actions'],original['actions'])
                    height=measures(f['state'],f['ref'])['worst_below_cm'] if len(f['state'])>=26 else None
                values[k]=dict(head=m[k].get('head_fast_deg'),pelvis=(rows[k].get('gait') or {}).get('actual_roll_span_deg'),
                               height=height,torso=m[k].get('torso_deg'))
            r=dict(coefficients=co.tolist(),fixed=fixed,values=values,left=rows['left_turn']['foot_slip_mean_m_s'])
            trials[label]=r
            atomic_json(log,record)
            return r
        base=evaluate(np.zeros(5))
        def objective(r):
            if not r['fixed']['historical'] or not r['fixed']['form'] or r['left']>base['left']+.0008:
                return float('inf')
            ratios=[]
            for k,v in r['values'].items():
                b=base['values'][k]
                if any(v[m] is None or v[m]>b[m]+tol for m,tol in (
                        ('head',.0015),('pelvis',.15),('height',.065),('torso',.10))):
                    return float('inf')
                ratios.append(.55*v['pelvis']/b['pelvis']+.45*v['head']/b['head'])
            return float(.8*max(ratios)+.2*r['left']/base['left'])
        center=np.zeros(5);rng=np.random.default_rng(512119)
        for generation,step in enumerate((.55,.32,.18)):
            directions=np.vstack((np.eye(5),rng.normal(size=(2,5))))
            directions/=np.linalg.norm(directions,axis=1)[:,None]
            co=np.vstack((center,center+step*directions,center-step*directions)).clip(-1.5,1.5)
            co[:,4]=co[:,4].clip(0,1)
            records=[evaluate(c) for c in co]
            costs=[objective(r) for r in records]
            win=int(np.argmin(costs))
            assert np.isfinite(costs[win])
            center=co[win]
            record['best']=records[win];record['completed_rounds']=generation+1
            atomic_json(log,record)
            print(generation,len(trials),center.round(3),round(costs[win],4),flush=True)
    for pct in (50,100):
        co=center*pct/100
        atomic_save(state(co),d/f'{pct}.pt')
        atomic_json(d/f'{pct}-sources.json',dict(source_sha256=digest(source),search_sha256=digest(log),parameters=co.tolist()))


if __name__=='__main__':
    main()

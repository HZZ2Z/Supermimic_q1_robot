"""Choose a support-share limit on calibration starts and check paired trigger decisions."""
import json

import numpy as np
import torch
from torch import nn

from landing_triggers import triggers
from screen import DEV,OUT,atomic_json,digest


def tally(rows,limit):
    kept=[r for r in rows if r[1]<=limit]
    hits=sum(int(hit) for hit,_ in kept)
    return dict(hits=hits, false=len(kept)-hits, precision=hits/max(1,len(kept)))


def main():
    torch.set_num_threads(1)
    src=OUT/'landing-starts-r73';out=OUT/'landing-support-r78';out.mkdir(exist_ok=True)
    blob=torch.load(src/'predictor.pt',weights_only=True)
    setting=json.loads((src/'triggers.json').read_text())
    assert setting['predictor_sha']==digest(src/'predictor.pt')
    model=nn.Sequential(nn.Linear(len(blob['mean']),24),nn.Tanh(),nn.Linear(24,1))
    model.load_state_dict(blob['model'])
    groups={}
    for split,seeds in [('calibration',range(887009,887011)),('test',range(887011,887015))]:
        groups[split]={}
        for name in DEV:
            rows=[]
            for seed in seeds:
                with np.load(src/f'{name}-{seed}.npz') as f,torch.no_grad():
                    x=torch.from_numpy(f['x'])
                    p=model(((x-blob['mean'])/blob['scale']).clamp(-8,8)).sigmoid().numpy().reshape(-1,2)
                    support=x[:,20].numpy().reshape(-1,2)
                    np.testing.assert_allclose(support.sum(1),1.,atol=1e-6)
                    y=f['y'].reshape(-1,2)
                for foot in (0,1):
                    for tick in triggers(p[:,foot],setting['threshold']):
                        rows.append((bool(y[tick,foot]),float(support[tick,foot])))
            groups[split][name]=rows
    cal=sum(groups['calibration'].values(),[])
    base=tally(cal,1.)
    grid=[.05,.075,.10,.125,.15,.175,.20,.25,.35,1.]
    candidates=[(t,tally(cal,t)) for t in grid if tally(cal,t)['hits']>=.85*base['hits']]
    limit,best=max(candidates,key=lambda v:(v[1]['precision'],v[1]['hits']))
    result=dict(predictor_sha=setting['predictor_sha'],probability=setting['threshold'],max_support=limit,
                calibration=dict(baseline=base,selected=best),
                test={k:dict(baseline=tally(rows,1.),selected=tally(rows,limit)) for k,rows in groups['test'].items()})
    atomic_json(out/'gate.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()

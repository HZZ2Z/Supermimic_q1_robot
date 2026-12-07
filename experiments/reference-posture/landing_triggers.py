"""Calibrate a once-per-landing trigger on separate episodes before changing the actor."""
import itertools
from pathlib import Path

import numpy as np
import torch
from torch import nn

from screen import DEV,OUT,atomic_json,digest


def triggers(prob,threshold):
    active=prob>=threshold
    rising=np.flatnonzero(active & ~np.r_[False,active[:-1]])
    selected=[]
    for t in rising:
        if not selected or t-selected[-1]>=10:
            selected.append(int(t))
    return selected


def evaluate(episodes,threshold):
    tp,fp,miss,leads=0,0,0,[]
    for prob,truth in episodes:
        for foot in (0,1):
            y=truth[:,foot]
            edges=np.flatnonzero(np.diff(np.r_[False,y,False].astype(int)))
            windows=list(map(tuple,edges.reshape(-1,2)))
            hit=set()
            for t in triggers(prob[:,foot],threshold):
                match=next((i for i,(a,b) in enumerate(windows) if a<=t<b and i not in hit),None)
                if match is None:
                    fp+=1
                else:
                    tp+=1;hit.add(match);leads.append(int(windows[match][1]-t))
            miss+=len(windows)-len(hit)
    return dict(correct=tp,false=fp,missed=miss,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+miss),
                lead_ticks={k:leads.count(k) for k in sorted(set(leads))})


def main():
    torch.set_num_threads(1)
    d=OUT/'landing-starts-r73'
    blob=torch.load(d/'predictor.pt',weights_only=True)
    mean,scale=blob['mean'],blob['scale']
    model=nn.Sequential(nn.Linear(len(mean),24),nn.Tanh(),nn.Linear(24,1))
    model.load_state_dict(blob['model']);model.eval()
    sets={}
    for key,seeds in [('calibration',range(887009,887011)),('test',range(887011,887015))]:
        sets[key]={}
        for name in DEV:
            episodes=[]
            for seed in seeds:
                with np.load(d/f'{name}-{seed}.npz') as f,torch.no_grad():
                    x=torch.from_numpy(f['x'])
                    probs=model(((x-mean)/scale).clamp(-8,8)).sigmoid().numpy().reshape(-1,2)
                    episodes.append((probs,f['y'].reshape(-1,2)))
            sets[key][name]=episodes
    train=list(itertools.chain.from_iterable(sets['calibration'].values()))
    options={float(t):evaluate(train,t) for t in np.linspace(.05,.95,91)}
    usable={t:r for t,r in options.items() if r['precision']>=.70 and r['correct']>=10}
    fallback=not bool(usable)
    if fallback:
        def score(t):
            row=options[t]
            return 2*row['correct']/max(1,2*row['correct']+row['false']+row['missed'])
        threshold=max(options,key=score)
    else:
        threshold=max(usable,key=lambda t:(usable[t]['recall'],usable[t]['precision']))
    result=dict(predictor_sha=digest(d/'predictor.pt'),threshold=threshold,
                calibration_reached_70_precision=not fallback,
                calibration=options[threshold],test={k:evaluate(v,threshold) for k,v in sets['test'].items()})
    atomic_json(d/'triggers.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()

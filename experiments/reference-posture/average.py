"""Average neighbouring self-trained heads without touching their checkpoints."""
import argparse
import torch
from screen import OUT,PARENT_SHA,atomic_json,digest
from supermimic.checkpoint import atomic_save

def common_settings(states):
    defaults=dict(waist_gain=0.,waist_window=1,waist_ff=torch.empty(0),waist_rate=.026,
                  waist_response_weights=torch.empty(0),waist_response_gain=0.,
                  support_fit=torch.empty(0),support_gains=torch.empty(0),coronal_weights=torch.empty(0),coronal_gain=0.,
                  heading_gain=0.,heading_shift=0,heading_allocation=1.,heading_risk_gain=0.,placement_gain=0.)
    settings={key:states[0].get(key,value) for key,value in defaults.items()}
    for state in states[1:]:
        for key,value in settings.items():
            if not torch.equal(torch.as_tensor(state.get(key,defaults[key])),torch.as_tensor(value)):
                raise ValueError(f"Cannot average policies with different {key}")
    return settings


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('first',type=int)
    p.add_argument('last',type=int)
    a=p.parse_args()
    d=OUT/a.run
    sources=[d/f'{step}.pt' for step in range(a.first,a.last+1,25)]
    states=[torch.load(s,weights_only=True) for s in sources]
    assert all(s['parent']==PARENT_SHA for s in states)
    settings=common_settings(states)
    state={k:torch.stack([s['head'][k] for s in states]).mean(0) for k in states[0]['head']}
    label=f'{a.first}{a.last:04d}'
    atomic_save(dict(head=state,parent=PARENT_SHA,**settings),d/f'{label}.pt')
    atomic_json(d/f'{label}-sources.json',{p.name:digest(p) for p in sources})
    print(label)

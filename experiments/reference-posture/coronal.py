"""Mirror physical pelvis-correction examples across feet and fit a shared controller."""
import argparse

import numpy as np
import torch

from fit_contact_head import policy_inputs
from pelvis_load import pelvis_error
from refine import NaturalActor
from screen import OUT, DEV, atomic_json, bundle, digest, measure, run_cases
from search import read
from support_height import support_features
from supermimic.checkpoint import atomic_save


def features(h, g, support):
    def shares(history):
        p = (support_features(history)@support).sigmoid()
        return torch.stack((p,1-p),1)
    s = h.new_tensor([1.,-1.])
    p = shares(h)
    e = pelvis_error(h,g)[:,None]*s
    up = -h[:,:,47:50]
    roll = torch.atan2(up[:,:,1],up[:,:,2])
    rate = (roll[:,-1]-roll[:,-2])[:,None]*s
    joints = h[:,-1,:12].reshape(-1,2,6)
    desired = (2*g[:,7:19]-g[:,64:76]).reshape(-1,2,6)
    leg = (joints[:,:,0]-joints.flip(1)[:,:,0])
    residual = joints-desired
    return torch.stack((torch.ones_like(p),p,p-shares(h[:,:-1]),e,p*e,rate,p*rate,
                        leg,leg*p,s*residual[:,:,1],s*residual[:,:,5]),-1)


def correct(h,g,legs,support,weights,gain,lower,upper):
    delta=(features(h,g,support)@weights).clamp(-.1,.1)
    delta=delta*h.new_tensor([1.,-1.])[None,:,None]*gain
    ids=[1,5,7,11]
    result=legs.clone()
    result[:,ids]=(legs[:,ids]+delta.flatten(1)).clamp(lower[ids],upper[ids])
    return result


def fit(rows):
    x,y=map(np.concatenate,zip(*rows))
    scale=x.std(0).clip(.005)
    scale[0]=1
    a=x/scale
    w=np.linalg.solve(a.T@a + len(a)*.03*np.eye(a.shape[1]),a.T@y)
    return w/scale[:,None]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('source',nargs='+',help='Pairs of replay and physical-label directories')
    args=p.parse_args()
    if len(args.source)%2: p.error('Each replay directory needs a label directory')
    torch.set_num_threads(1)
    d=OUT/args.run;d.mkdir(exist_ok=True)
    data=bundle(d)
    parent=OUT/'hip-roll-distill-r35/40.pt'
    actor=NaturalActor(data,True).eval()
    blob=torch.load(parent,weights_only=True)
    actor.load_head(blob)
    batches={k:[] for k in DEV}
    sources={}
    for replay,labels in zip(args.source[::2],args.source[1::2]):
        path=OUT/labels/'events.json'
        sources[labels]=digest(path)
        events=read(path)
        for name in DEV:
            trace=OUT/replay/f'{name}.npz'
            assert data[2][name].split in ('train','retention') and digest(trace)==events[name]['replay_sha256']
            with np.load(trace) as f:
                h,g=policy_inputs(data,data[2][name],torch.from_numpy(f['state'][:-1]))
                with torch.no_grad():
                    torch.testing.assert_close(actor(h,g),torch.from_numpy(f['actions']),atol=3e-4,rtol=1e-4)
                    x=features(h,g,actor.support_fit).double().numpy()
            indices=list(range(25))
            y=[np.zeros((2,2)) for _ in indices]
            for event in events[name]['events']:
                foot=event['foot']
                correction=np.zeros((2,2))
                correction[foot]=np.array(event['correction'])[[1,5]]*(1-2*foot)
                for j,weight in enumerate((.5,1.,1.,.65,.30)):
                    indices.append(event['begin']+j)
                    y.append(weight*correction)
            batches[name].append((x[indices].reshape(-1,x.shape[-1]),np.asarray(y).reshape(-1,2)))
    def train(names):
        return fit([row for name in names for row in batches[name]])
    cv={}
    for name in DEV:
        w=train([k for k in DEV if k!=name])
        x,y=map(np.concatenate,zip(*batches[name]))
        cv[name]=dict(baseline_rms=float(np.mean(y*y)**.5),test_rms=float(np.mean((x@w-y)**2)**.5))
    weights=torch.tensor(train(DEV),dtype=torch.float32)
    assert weights.shape==(11,2) and weights.isfinite().all()
    atomic_save(weights,d/'weights.pt')
    atomic_json(d/'fit.json',dict(parent_sha256=digest(parent),training=sources,leave_one_route_out=cv))
    print(cv,flush=True)
    for pct in (40,75,100):
        out=d/f'eval-{pct}';out.mkdir(exist_ok=True)
        state=dict(blob,coronal_weights=weights,coronal_gain=pct/100)
        atomic_save(state,d/f'{pct}.pt')
        atomic_json(d/f'{pct}-sources.json',dict(parent_sha256=digest(parent),fit_sha256=digest(d/'fit.json'),gain=pct/100))
        actor.load_head(state)
        rows=run_cases(actor,data,DEV,out,record=True)
        atomic_json(out/'rows.json',rows)
        atomic_json(out/'metrics.json',{k:measure(out,k) for k in DEV})
        print(pct,[(k,r['steps'],round(r['gait']['actual_roll_span_deg'],2)) for k,r in rows.items()],flush=True)


if __name__=='__main__':
    main()

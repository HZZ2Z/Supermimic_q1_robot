"""Transfer only the donor's lateral leg commands onto the current student features."""
import argparse

import numpy as np
import torch

from fit_contact_head import policy_inputs
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,bundle,digest
from supermimic.checkpoint import atomic_save


def fit(rows):
    x,y=map(np.concatenate,zip(*rows))
    center=x.mean(0)
    scale=x.std(0).clip(.03)
    z=np.column_stack((np.ones(len(x)),(x-center)/scale))
    reg=np.eye(z.shape[1])*(len(z)*.008)
    reg[0,0]=0.
    coefficients=np.linalg.solve(z.T@z+reg,z.T@y)
    w=coefficients[1:]/scale[:,None]
    return w,coefficients[0]-center@w


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('student');p.add_argument('donor');p.add_argument('out')
    p.add_argument('traces',nargs='+')
    a=p.parse_args();d=OUT/a.out
    d.mkdir(exist_ok=True);data=bundle(d)
    torch.set_num_threads(1)
    student=NaturalActor(data,True).eval();donor=NaturalActor(data,True).eval()
    parent=torch.load(OUT/a.student,weights_only=True)
    student.load_head(parent); donor.load_head(torch.load(OUT/a.donor,weights_only=True))
    ids=[1,5,7,11]
    rows={}
    provenance={}
    with torch.no_grad():
        for k in DEV:
            assert data[2][k].split in ('train','retention')
            xs,ys=[],[]
            for directory in a.traces:
                path=OUT/directory/f'{k}.npz'
                with np.load(path) as f: states=torch.from_numpy(f['state'][:-1])
                h,g=policy_inputs(data,data[2][k],states)
                xs.append(student.head[:-1](student.inputs(h,g)).double().numpy())
                ys.append((donor(h,g)-student(h,g))[:,ids].double().numpy())
                provenance[str(path.relative_to(OUT))]=digest(path)
            rows[k]=(np.concatenate(xs),np.concatenate(ys))
    cv={}
    for k,(x,y) in rows.items():
        w,b=fit([r for key,r in rows.items() if key!=k])
        cv[k]=dict(zero_rms=float(np.mean(y*y)**.5),predicted_rms=float(np.mean((y-x@w-b)**2)**.5))
    atomic_json(d/'fit.json',dict(routes=cv,trace_sha256=provenance))
    w,b=fit(list(rows.values()))
    for mode,channels in [('hip',[0,2]),('ankle',[1,3]),('both',list(range(4)))]:
        for pct in [20,45]:
            key={'hip':1000,'ankle':2000,'both':3000}[mode]+pct
            head={k:v.clone() for k,v in parent['head'].items()}
            out_ids=[ids[i] for i in channels]
            head['4.weight'][out_ids]+=torch.from_numpy(w[:,channels].T).float()*(pct/100)
            head['4.bias'][out_ids]+=torch.from_numpy(b[channels]).float()*(pct/100)
            other=[i for i in range(12) if i not in out_ids]
            assert torch.equal(head['4.weight'][other],parent['head']['4.weight'][other])
            atomic_save(dict(parent,head=head),d/f'{key}.pt')
            atomic_json(d/f'{key}-sources.json',dict(parent_sha256=digest(OUT/a.student),donor_sha256=digest(OUT/a.donor),
                        fit_sha256=digest(d/'fit.json'),joints=out_ids,fraction=pct/100))
    print(cv)

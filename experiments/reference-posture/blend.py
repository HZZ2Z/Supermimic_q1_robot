"""Interpolate compatible residual heads along the same training lineage."""
import argparse
import torch
from average import common_settings
from screen import OUT,PARENT_SHA,atomic_json,digest
from supermimic.checkpoint import atomic_save

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('a')
    p.add_argument('b')
    p.add_argument('dest')
    p.add_argument('percent',type=int,nargs='+')
    a=p.parse_args()
    paths=[OUT/a.a,OUT/a.b]
    checkpoints=[torch.load(f,weights_only=True) for f in paths]
    assert all(x['parent']==PARENT_SHA for x in checkpoints)
    settings=common_settings(checkpoints)
    d=OUT/a.dest
    d.mkdir(exist_ok=True)
    x,y=[c['head'] for c in checkpoints]
    for w in a.percent:
        assert 0<=w<=100
        weights={k:torch.lerp(v,y[k],w/100) for k,v in x.items()}
        atomic_save(dict(head=weights,parent=PARENT_SHA,**settings),d/f'{w}.pt')
        atomic_json(d/f'{w}-sources.json',dict(inputs={str(f):digest(f) for f in paths},percent=w))

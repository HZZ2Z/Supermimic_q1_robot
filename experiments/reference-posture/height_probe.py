"""Closed-loop pelvis-height feedback through the estimated supporting leg."""
import argparse
import json

import torch

from refine import NaturalActor
from screen import DEV, OUT, atomic_json, bundle, measure, run_cases
from start_height import measures
from support_height import support_features
import numpy as np


class HeightProbe(torch.nn.Module):
    def __init__(self, actor, weights, gain, mode="extension"):
        super().__init__()
        self.actor=actor
        self.register_buffer('support',weights)
        self.gain=gain
        self.mode=mode
        if mode=="fitted":
            fit=json.loads((OUT/'support-height-r22/search.json').read_text())
            self.register_buffer("direction",weights.new_tensor(fit["best_gains"])*gain)

    def reset(self,seed=None):
        self.actor.reset(seed)

    def forward(self,h,g):
        action=self.actor(h,g)
        if self.mode=="fitted":
            from height_search import height_action
            return height_action(h,g,action,self.support,self.direction.expand(len(h),-1),
                                 self.actor.base.lower,self.actor.base.upper)
        up=-h[:,-1,47:50]
        # The first public target is 20 ms ahead; align its height with the observed pelvis.
        dz=((g[:,:3]-.06*g[:,29:32])*up).sum(-1)
        left=(support_features(h)@self.support).sigmoid()
        share=torch.stack((left,1-left),dim=-1)
        if self.mode=="extension":
            extension=2*self.gain*(dz-.004).clamp(0,.04)[:,None]*share
            delta=extension[:,:,None]*h.new_tensor([.45,0,0,-1,.55,0])
        else:
            gate=((dz-.002)/.016).clamp(0,1)
            # Extrapolate by one public goal sample to align joint errors to the current pose.
            ref=2*g[:,7:19]-g[:,64:76]
            error=(ref-h[:,-1,:12]).reshape(-1,2,6)
            mask={"hips": [1,1,1,0,0,0], "ankles": [0,0,0,0,1,1], "both": [1,1,1,0,1,1]}[self.mode]
            delta=2*self.gain*gate[:,None,None]*share[:,:,None]*error*h.new_tensor(mask)
            delta=delta.clamp(-.18,.18)
        action[:,:12]=(action[:,:12]+delta.flatten(1)).clamp(self.actor.base.lower[:12],self.actor.base.upper[:12])
        return action


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('gain',nargs='+',type=float)
    p.add_argument('--mode',choices=['extension','hips','ankles','both','fitted'],default='extension');a=p.parse_args()
    support_dir=OUT/'support-height-r21'
    d=support_dir if a.mode=='extension' else OUT/f'support-pose-r23-{a.mode}'
    d.mkdir(exist_ok=True);data=bundle(d)
    torch.set_num_threads(1)
    actor=NaturalActor(data,True).eval()
    actor.load_head(torch.load(OUT/'waist-rate-r15/10.pt',weights_only=True))
    weights=torch.from_numpy(np.load(support_dir/'support.npy')).float()
    for gain in a.gain:
        dest=d/f'eval-{gain:g}';dest.mkdir(exist_ok=True)
        test=HeightProbe(actor,weights,gain,a.mode).eval()
        rows=run_cases(test,data,DEV,dest,record=True)
        atomic_json(dest/'rows.json',rows)
        atomic_json(dest/'metrics.json',{k:measure(dest,k) for k in DEV})
        heights={}
        for k in DEV:
            with np.load(dest/f'{k}.npz') as f:
                heights[k]=measures(f['state'],f['ref'])
        atomic_json(dest/'startup-height.json',heights)
        print(gain,[(r['steps'],round(heights[k]['worst_below_cm'],2),round(r['foot_slip_mean_m_s'],3)) for k,r in rows.items()],flush=True)

"""Rejoin the nominal path smoothly after an observed initial horizontal displacement."""
import argparse

import numpy as np
import torch
from torch.nn.functional import normalize

from refine import NaturalActor
from screen import DEV,OUT,atomic_json,bundle,digest,measure,run_cases
from startup_yaw import StartupHeading
from turn_starts import paired_turns


def pole_frame(h:torch.Tensor)->torch.Tensor:
    up=normalize(-h[:,-1,47:50],dim=1)
    poles=h[:,-1,72:78].reshape(-1,3,2)
    xy=poles[:,1]-poles[:,0]
    dz=-(xy*up[:,:2]).sum(1,keepdim=True)/up[:,2:3].clamp_min(.3)
    along=normalize(torch.cat((xy,dz),1),dim=1)
    return torch.stack((along,torch.linalg.cross(up,along)),1)


def offset_coordinates(h:torch.Tensor,g:torch.Tensor)->torch.Tensor:
    # The first visible velocity is a centred difference between reference frames 0 and 2.
    root=g[:,57:60]-.12*g[:,29:32]
    anchor=(pole_frame(h)*root[:,None]).sum(2)
    # Exact nominal starts leave sub-micrometre roundoff after float32 pose reconstruction.
    return torch.where(anchor.square().sum(1,keepdim=True)>1e-10,anchor,torch.zeros_like(anchor))


def registered_goal(h:torch.Tensor,g:torch.Tensor,anchor:torch.Tensor,step:int,duration:int)->torch.Tensor:
    if step>=duration:
        return g
    frame=pole_frame(h)
    offset=(anchor[:,:,None]*frame).sum(1)
    out=g.reshape(-1,10,57).clone()
    phase=((torch.arange(1,11,device=g.device,dtype=g.dtype)+step)/float(duration)).clamp(0,1)
    keep=1.-phase.square()*(3-2*phase)
    derivative=(-6*phase+6*phase.square())/(duration*.02)
    out[:,:,:3]-=keep[None,:,None]*offset[:,None]
    out[:,:,29:32]-=derivative[None,:,None]*offset[:,None]/3
    return out.flatten(1)


class RegisteredStart(torch.nn.Module):
    def __init__(self,actor,duration,fraction):
        super().__init__()
        self.actor=actor;self.duration=duration;self.fraction=fraction
        self.anchor=None;self.step=0

    def reset(self,seed=None):
        self.anchor=None;self.step=0;self.actor.reset(seed)

    def forward(self,h,g):
        if self.anchor is None:
            self.anchor=offset_coordinates(h,g)*self.fraction
        adjusted=registered_goal(h,g,self.anchor,self.step,self.duration)
        self.step+=1
        return self.actor(h,adjusted)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--frames',type=int,required=True);p.add_argument('--fraction',type=float,default=1.)
    p.add_argument('--yaw-hold',type=int,default=0)
    p.add_argument('--case',choices=['fixed','left_turn','right_turn'],required=True)
    p.add_argument('--first-seed',type=int,default=795305);p.add_argument('--count',type=int,default=16)
    args=p.parse_args()
    if args.frames<=0 or not 0<=args.fraction<=1 or args.yaw_hold<0 or args.count<1: p.error('Invalid start parameters')
    torch.set_num_threads(1)
    d=OUT/'start-alignment-r62'/f'frames-{args.frames}-fraction-{args.fraction:g}-yaw-{args.yaw_hold}'
    d.mkdir(parents=True,exist_ok=True);data=bundle(d)
    source=OUT/'coronal-cross-r45/10100.pt'
    parent=NaturalActor(data,True).eval();parent.load_head(torch.load(source,weights_only=True))
    actor=RegisteredStart(StartupHeading(parent,args.yaw_hold,10,0.) if args.yaw_hold else parent,args.frames,args.fraction).eval()
    atomic_json(d/'settings.json',dict(parent_sha256=digest(source),registration_frames=args.frames,
                                       offset_fraction=args.fraction,startup_yaw_hold=args.yaw_hold))
    if args.case=='fixed':
        rows=run_cases(actor,data,DEV,d,record=True)
        atomic_json(d/'rows.json',rows);atomic_json(d/'metrics.json',{k:measure(d,k) for k in DEV})
        print([(k,r['steps'],round(r['foot_slip_mean_m_s'],4)) for k,r in rows.items()],flush=True)
    else:
        sub=d/f'{args.case}-{args.first_seed}-{args.count}';sub.mkdir(exist_ok=True)
        rows=paired_turns(actor,data,sub,args.case,args.first_seed,args.count)
        atomic_json(sub/'paired.json',dict(settings_sha256=digest(d/'settings.json'),rows=rows))
        print(d.name,args.case,sum(r['completed'] for r in rows),'/',len(rows),flush=True)

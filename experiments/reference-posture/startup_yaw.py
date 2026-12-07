"""Test whether early heading guidance prevents the first unrecoverable step."""
import argparse
import math

import torch

from heading_probe import correct_heading
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,bundle,digest,measure,run_cases
from turn_starts import paired_turns


class StartupHeading(torch.nn.Module):
    def __init__(self,actor,hold,fade,floor,initial=.5):
        super().__init__()
        self.actor=actor;self.hold=hold;self.fade=fade;self.floor=floor;self.initial=initial;self.step=0

    def reset(self,seed=None):
        self.step=0;self.actor.reset(seed)

    def weight(self):
        x=max(0.,min(1.,(self.step-self.hold)/self.fade))
        return self.initial+(self.floor-self.initial)*(x*x*(3-2*x))

    def forward(self,h,g):
        u=self.actor(h,g)
        gain=self.weight();self.step+=1
        if gain>0:
            u[:,:12]=correct_heading(h,g,u[:,:12],self.actor.support_fit,gain,0,self.actor.base.lower,self.actor.base.upper,.5)
        return u


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--hold',type=int,required=True)
    p.add_argument('--fade',type=int,default=10);p.add_argument('--floor',type=float,default=0.)
    p.add_argument('--initial',type=float,default=.5)
    p.add_argument('--case',choices=['fixed','left_turn','right_turn'],required=True)
    p.add_argument('--first-seed',type=int,default=795305);p.add_argument('--count',type=int,default=16)
    args=p.parse_args()
    if args.hold<0 or args.fade<1 or not 0<=args.floor<=args.initial or not math.isfinite(args.initial) or args.count<1:
        p.error('Invalid startup duration, floor or number of episodes')
    torch.set_num_threads(1)
    name=f'hold-{args.hold}-fade-{args.fade}-floor-{args.floor:g}'
    if args.initial!=.5: name+=f'-initial-{args.initial:g}'
    d=OUT/'startup-yaw-r60'/name
    d.mkdir(parents=True,exist_ok=True)
    data=bundle(d);base=NaturalActor(data,True).eval()
    source=OUT/'coronal-cross-r45/10100.pt'
    base.load_head(torch.load(source,weights_only=True))
    actor=StartupHeading(base,args.hold,args.fade,args.floor,args.initial).eval()
    actor.step=args.hold+args.fade
    assert abs(actor.weight()-args.floor)<1e-12
    actor.reset();assert actor.weight()==args.initial and actor.step==0
    atomic_json(d/'settings.json',dict(parent_sha256=digest(source),hold=args.hold,fade=args.fade,floor=args.floor,start_gain=args.initial))
    if args.case=='fixed':
        rows=run_cases(actor,data,DEV,d,record=True)
        atomic_json(d/'rows.json',rows);atomic_json(d/'metrics.json',{k:measure(d,k) for k in DEV})
        print([(k,r['steps'],round(r['foot_slip_mean_m_s'],4)) for k,r in rows.items()],flush=True)
    else:
        out=d/f'{args.case}-{args.first_seed}-{args.count}';out.mkdir(exist_ok=True)
        rows=paired_turns(actor,data,out,args.case,args.first_seed,args.count)
        atomic_json(out/'paired.json',dict(settings_sha256=digest(d/'settings.json'),rows=rows))
        print(d.name,args.case,sum(r['completed'] for r in rows),'/',len(rows),flush=True)

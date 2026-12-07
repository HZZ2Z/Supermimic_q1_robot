"""Export early heading guidance with an episode clock reset by the course API."""
import argparse
from typing import Optional

import numpy as np
import torch

from fit_contact_head import policy_inputs
from heading_probe import correct_heading
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,bundle,digest,measure,run_cases
from startup_yaw import StartupHeading
from start_alignment import RegisteredStart,offset_coordinates,registered_goal


class GuidedAction(torch.nn.Module):
    def __init__(self,base):
        super().__init__()
        self.base=base

    def forward(self,h,g,gain):
        action=self.base(h,g)
        legs=correct_heading(h,g,action[:,:12],self.base.support_fit,gain,0,self.base.base.lower,self.base.base.upper,.5)
        return torch.cat((legs,action[:,12:]),1)


class EpisodeClock(torch.nn.Module):
    def __init__(self,core,hold,fade,initial,floor,registration=0,fraction=1.):
        super().__init__()
        self.core=core;self.hold=int(hold);self.fade=int(fade)
        self.initial=float(initial);self.floor=float(floor);self.step=0
        self.registration=int(registration);self.fraction=float(fraction)
        self.register_buffer('anchor',torch.zeros(1,2))

    @torch.jit.export
    def reset(self,seed: Optional[int]=None):
        self.step=0
        self.anchor.zero_()

    def forward(self,h:torch.Tensor,g:torch.Tensor)->torch.Tensor:
        if self.registration>0 and self.step<self.registration:
            if self.step==0:
                self.anchor.copy_(offset_coordinates(h,g)*self.fraction)
            g=registered_goal(h,g,self.anchor,self.step,self.registration)
        x=min(1.,max(0.,(self.step-self.hold)/float(self.fade)))
        gain=self.initial+(self.floor-self.initial)*(x*x*(3.-2.*x))
        self.step+=1
        return self.core(h,g,torch.full((1,1),gain,dtype=h.dtype,device=h.device))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('run');p.add_argument('index',type=int)
    p.add_argument('--hold',type=int,required=True);p.add_argument('--fade',type=int,default=10)
    p.add_argument('--initial',type=float,default=.5);p.add_argument('--floor',type=float,default=0.)
    p.add_argument('--registration-frames',type=int,default=0);p.add_argument('--fraction',type=float,default=1.)
    p.add_argument('--source',default='coronal-cross-r45/10100.pt',help='Self-trained starting checkpoint, relative to the experiment output root')
    args=p.parse_args()
    if args.hold<0 or args.fade<=0 or not 0<=args.floor<=args.initial or args.registration_frames<0 or not 0<=args.fraction<=1:
        p.error('Invalid gain or registration schedule')
    torch.set_num_threads(1);d=OUT/args.run;d.mkdir(exist_ok=True)
    src=OUT/args.source
    data=bundle(d);base=NaturalActor(data,True).eval();base.load_head(torch.load(src,weights_only=True))
    eager=StartupHeading(base,args.hold,args.fade,args.floor,args.initial).eval()
    if args.registration_frames:
        eager=RegisteredStart(eager,args.registration_frames,args.fraction).eval()
    out=d/f'eval-{args.index}';out.mkdir(exist_ok=True)
    rows=run_cases(eager,data,DEV,out,record=True)
    atomic_json(out/'rows.json',rows);atomic_json(out/'metrics.json',{k:measure(out,k) for k in DEV})
    with np.load(out/'straight.npz') as trace:
        h,g=policy_inputs(data,data[2]['straight'],torch.from_numpy(trace['state'][:-1]))
    with torch.no_grad():
        core=torch.jit.trace(GuidedAction(base).eval(),(h[:1],g[:1],h.new_tensor([[args.initial]])),
                             check_inputs=[(h[4:5],g[4:5],h.new_tensor([[args.floor]]))])
        actor=torch.jit.script(EpisodeClock(core,args.hold,args.fade,args.initial,args.floor,args.registration_frames,args.fraction)).eval()
        path=d/f'{args.index}-policy.pt';tmp=path.with_suffix('.tmp')
        actor.save(str(tmp));restored=torch.jit.load(str(tmp)).eval()
        for seed in (1,7,9):
            if args.registration_frames and seed!=1:
                training_seed=805101 if seed==7 else 805102
                with np.load(OUT/f'right-recovery-r56-805101-40/{training_seed}.npz') as f:
                    h,g=policy_inputs(data,data[2]['right_turn'],torch.from_numpy(f['state'][:-1]))
            eager.reset(seed);restored.reset(seed)
            for i in range(min(len(h),max(args.hold+args.fade,args.registration_frames)+20)):
                torch.testing.assert_close(restored(h[i:i+1],g[i:i+1]),eager(h[i:i+1],g[i:i+1]),atol=1e-6,rtol=1e-6)
        tmp.replace(path)
    atomic_json(d/f'{args.index}-sources.json',dict(parent_sha256=digest(src),initial=args.initial,
                floor=args.floor,hold=args.hold,fade=args.fade,registration_frames=args.registration_frames,
                fraction=args.fraction,trained_without_teacher_warmup=True))
    atomic_json(d/f'{args.index}-export.json',dict(policy_sha256=digest(path),reset_checks=3))
    print('Exported the public two-input policy and verified three episode resets.',flush=True)


if __name__=='__main__':
    main()

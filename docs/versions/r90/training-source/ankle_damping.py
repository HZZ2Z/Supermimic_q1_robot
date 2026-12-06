"""Damp only fast ankle velocity tracking errors relative to the public motion preview."""
import math

import numpy as np
import torch
from torch import nn

from fit_contact_head import policy_inputs
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,bundle,digest,measure,run_cases


class AnkleDamping(nn.Module):
    def __init__(self,policy,gain,scale,lower,upper,support=None,stance_gain=None):
        super().__init__()
        self.policy=policy
        self.gain=float(gain)
        self.stance_gain=float(gain if stance_gain is None else stance_gain)
        self.support=support
        self.scale=float(scale)
        self.alpha=1.-math.exp(-2*math.pi*3*.02)
        self.register_buffer('ids',torch.tensor([4,5,10,11]))
        self.register_buffer('lower',lower)
        self.register_buffer('upper',upper)
        self.register_buffer('ref_velocity',torch.zeros(1,4))
        self.register_buffer('slow_error',torch.zeros(1,4))
        self.frames=0

    @torch.jit.export
    def reset(self,seed:int=0):
        self.policy.reset(seed);self.frames=0
        self.ref_velocity.zero_();self.slow_error.zero_()

    def forward(self,h:torch.Tensor,g:torch.Tensor)->torch.Tensor:
        action=self.policy(h,g)
        if self.frames>0:
            error=h[:,-1,22+self.ids]-self.ref_velocity
            if self.frames==1:
                self.slow_error.copy_(error)
            self.slow_error.add_(self.alpha*(error-self.slow_error))
            fast=error-self.slow_error
            if self.support is None:
                correction=-self.gain*fast/self.scale
            else:
                left=self.support(h)
                share=torch.stack((left,left,1-left,1-left),1)
                correction=-(self.gain+(self.stance_gain-self.gain)*share)*fast/self.scale
            correction=correction.clamp(-.045,.045)
            action[:,self.ids]=(action[:,self.ids]+correction).clamp(self.lower[self.ids],self.upper[self.ids])
        self.ref_velocity.copy_(10*g[:,35+self.ids])
        self.frames+=1
        return action


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    d=OUT/'ankle-damping-r85';d.mkdir(exist_ok=True)
    src=OUT/'landing-reviewed-r78/policy.pt';data=bundle(d)
    robot=data[0];bounds=NaturalActor(data,True).eval().base
    with np.load(OUT/'landing-reviewed-r78/five/straight.npz') as f:
        h,g=policy_inputs(data,data[2]['straight'],torch.from_numpy(f['state'][:-1]))
    for index,seconds in [(0,0.),(5,.005),(10,.010)]:
        base=torch.jit.load(str(src)).eval()
        wrapped=AnkleDamping(base,seconds,robot.action_scale,bounds.lower,bounds.upper).eval()
        saved=torch.jit.script(wrapped);tmp=d/f'{index}.tmp';saved.save(str(tmp))
        fresh=torch.jit.load(str(tmp)).eval()
        for seed,begin in [(5,0),(7,50)]:
            fresh.reset(seed);wrapped.reset(seed)
            for i in range(begin,begin+24):
                torch.testing.assert_close(fresh(h[i:i+1],g[i:i+1]),wrapped(h[i:i+1],g[i:i+1]),rtol=0,atol=1e-6)
        dest=d/f'{index}-policy.pt';tmp.replace(dest)
        out=d/f'eval-{index}';out.mkdir(exist_ok=True)
        rows=run_cases(fresh,data,DEV,out,record=True)
        if index==0:
            for name in DEV:
                with np.load(out/f'{name}.npz') as a,np.load(OUT/f'landing-reviewed-r78/five/{name}.npz') as b:
                    np.testing.assert_array_equal(a['state'],b['state'])
        atomic_json(out/'rows.json',rows)
        atomic_json(out/'metrics.json',{k:measure(out,k) for k in DEV})
        atomic_json(d/f'{index}-sources.json',dict(parent_sha=digest(src),gain_s=seconds,cutoff_hz=3.,sha256=digest(dest)))
        print(index,[(k,r['steps'],round(r['foot_slip_mean_m_s'],4)) for k,r in rows.items()],flush=True)


if __name__=='__main__':
    main()

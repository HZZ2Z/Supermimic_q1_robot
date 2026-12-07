"""Test removing slow heading drift before the existing fitted yaw feedback."""
import math
import json

import mujoco as mj
import numpy as np
import torch
from torch import nn

from axial_motion import measure as axial
from fit_contact_head import policy_inputs
from heading_fit import current,from_errors
from heading_probe import relative_heading
from pole_task.physics_student import angle_delta
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,bundle,digest,measure,run_cases
from shoulder_heading import heading_errors
from support_height import support_features


class Signal(nn.Module):
    def __init__(self,support):
        super().__init__()
        self.register_buffer('support',support)

    def forward(self,h,g):
        left=(support_features(h)@self.support).sigmoid()
        errors=torch.stack((current(heading_errors(h,g)),current(relative_heading(h,g))),1)
        return errors,torch.stack((left,1-left),1)


class HeadingBand(nn.Module):
    def __init__(self,base,signals,gains,cutoff,lower,upper):
        super().__init__()
        self.base=base;self.signals=signals
        self.alpha=1.-math.exp(-2*math.pi*cutoff*.02)
        self.ready=False
        self.register_buffer('slow',torch.zeros(1,2))
        self.register_buffer('gains',torch.tensor(gains,dtype=torch.float32)[None])
        self.register_buffer('ids',torch.tensor([13,2,8]))
        self.register_buffer('lower',lower[self.ids]);self.register_buffer('upper',upper[self.ids])

    @torch.jit.export
    def reset(self,seed:int=0):
        self.base.reset(seed);self.ready=False;self.slow.zero_()

    def forward(self,h:torch.Tensor,g:torch.Tensor)->torch.Tensor:
        action=self.base(h,g)
        e,share=self.signals(h,g)
        if self.alpha>0:
            if not self.ready:
                self.slow.copy_(e);self.ready=True
            self.slow.add_(self.alpha*angle_delta(e,self.slow))
            e=angle_delta(e,self.slow)
        delta=from_errors(e[:,0],e[:,1],self.gains,share)
        return action.index_copy(1,self.ids,(action.index_select(1,self.ids)+delta).clamp(self.lower,self.upper))


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    d=OUT/'heading-band-r96';d.mkdir(exist_ok=True)
    src=OUT/'swing-clearance-r89/25-policy.pt';raw=OUT/'waist-closed-loop-r70/100.pt'
    fit=OUT/'heading-fit-r94/fit.json';cfg=json.loads(fit.read_text())
    assert cfg['parent_sha']==digest(src) and cfg['raw_sha']==digest(raw)
    w=.5*np.array(cfg['fitted'])
    data=bundle(d);actor=NaturalActor(data,True).eval();actor.load_head(torch.load(raw,weights_only=True))
    with np.load(src.parent/'eval-25/straight.npz') as f:
        h,g=policy_inputs(data,data[2]['straight'],torch.from_numpy(f['state'][:-1]))
    raw_signal=Signal(actor.support_fit).eval()
    sig=torch.jit.trace(raw_signal,(h[:1],g[:1]),check_trace=False).eval()
    torch.testing.assert_close(sig(h,g),raw_signal(h,g),atol=1e-6,rtol=1e-6)
    for ix,cutoff in [(0,0.),(35,.35),(70,.70)]:
        wrapped=HeadingBand(torch.jit.load(str(src)),sig,w,cutoff,actor.base.lower,actor.base.upper).eval()
        path=d/f'{ix}-policy.pt';tmp=path.with_suffix('.tmp')
        torch.jit.script(wrapped).save(str(tmp));tmp.replace(path)
        model=torch.jit.load(str(path)).eval()
        out=d/f'eval-{ix}';out.mkdir(exist_ok=True)
        rows=run_cases(model,data,DEV,out,record=True);angles={}
        for name in DEV:
            with np.load(out/f'{name}.npz') as f:
                if not cutoff:
                    with np.load(OUT/f'heading-feedback-r95/eval-50/{name}.npz') as b:
                        np.testing.assert_array_equal(f['state'],b['state'])
                q=f['state'][:,:29];m=mj.MjModel.from_xml_path(str(out/f'{name}.xml'))
                angles[name]=axial(m,q,f['ref'][:len(q)])
        atomic_json(out/'rows.json',rows);atomic_json(out/'metrics.json',{k:measure(out,k) for k in DEV});atomic_json(out/'axial-motion.json',angles)
        atomic_json(d/f'{ix}-sources.json',dict(parent_sha=digest(src),fit_sha=digest(fit),gains=w.tolist(),slow_cutoff_hz=cutoff,policy_sha=digest(path)))
        print(ix,[(n,round(angles[n]['shoulder_line_yaw']['gait_tracking_error_deg'],3),round(r['foot_slip_mean_m_s'],5)) for n,r in rows.items()],flush=True)


if __name__=='__main__':
    main()

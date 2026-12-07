"""Evaluate the learned waist/stance/swing yaw feedback in full closed-loop episodes."""
import argparse
import json

import mujoco as mj
import numpy as np
import torch
from torch import nn

from axial_motion import measure as axial
from fit_contact_head import policy_inputs
from heading_fit import arm_correction,correction
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,bundle,digest,measure,run_cases
from swing_heading import HeadingPolicy


class FittedYaw(nn.Module):
    def __init__(self,w,support,lower,upper,arms=False):
        super().__init__()
        self.register_buffer('gains',torch.tensor(w,dtype=torch.float32)[None])
        self.register_buffer('support',support)
        self.arms=arms
        self.register_buffer('ids',torch.tensor([13,14,18,16,20] if arms else [13,2,8]))
        self.register_buffer('low',lower[self.ids])
        self.register_buffer('high',upper[self.ids])

    def forward(self,h,g,action):
        delta=arm_correction(h,g,self.gains) if self.arms else correction(h,g,self.gains,self.support)
        return action.index_copy(1,self.ids,(action.index_select(1,self.ids)+delta).clamp(self.low,self.high))


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--arm-reaction',action='store_true')
    parser.add_argument('--r90',action='store_true',help='Calibrate the arm response on the accepted ankle-damped policy')
    args=parser.parse_args()
    if args.r90 and not args.arm_reaction:parser.error('R90 transfer uses the arm-reaction fit')
    torch.set_num_threads(1)
    run='heading-arms-full-r98' if args.arm_reaction else 'heading-feedback-r95'
    d=OUT/('heading-arms-r99' if args.r90 else run);d.mkdir(exist_ok=True)
    fit=OUT/('heading-arms-r97/fit.json' if args.arm_reaction else 'heading-fit-r94/fit.json');result=json.loads(fit.read_text())
    src=OUT/'swing-clearance-r89/25-policy.pt';base=src.parent/'eval-25'
    assert result['parent_sha']==digest(src)
    if args.r90:
        src=OUT/'damping-reviewed-r90/policy.pt';base=src.parent/'five'
    raw=OUT/'waist-closed-loop-r70/100.pt'
    assert result['raw_sha']==digest(raw)
    data=bundle(d);native=NaturalActor(data,True).eval()
    native.load_head(torch.load(raw,weights_only=True))
    with np.load(base/'nominal-01.npz') as f:
        h,g=policy_inputs(data,data[2]['nominal-01'],torch.from_numpy(f['state'][:-1]));a=torch.from_numpy(f['actions'])
    if args.arm_reaction:
        chosen=np.array(result['gains'][result['selected']])
        waist=np.array([chosen[0],0.,0.])
        variants=list(enumerate([0*chosen,.5*waist,.5*chosen,waist,chosen]))
        if args.r90:
            variants=[(0,0*chosen)]+[(i,.5*waist+fraction*(chosen-waist)) for i,fraction in enumerate((0.,.25,.5,.75),start=1)]
    else:
        variants=[(pct,np.array(result['fitted'])*(pct/100)) for pct in (0,25,50,100)]
    for pct,w in variants:
        fn=FittedYaw(w,native.support_fit,native.base.lower,native.base.upper,args.arm_reaction).eval()
        adjust=torch.jit.trace(fn,(h[:1],g[:1],a[:1]),check_trace=False)
        fast=adjust(h,g,a)
        torch.testing.assert_close(fast,fn(h,g,a),atol=2e-6,rtol=1e-6)
        other=[j for j in range(22) if j not in fn.ids.tolist()]
        torch.testing.assert_close(fast[:,other],a[:,other],rtol=0,atol=0)
        if args.arm_reaction:
            assert (fast[:,14:22]-a[:,14:22]).abs().max()<=.050001
        policy=torch.jit.script(HeadingPolicy(torch.jit.load(str(src)).eval(),adjust).eval())
        path=d/f'{pct}-policy.pt';tmp=path.with_suffix('.tmp');policy.save(str(tmp));tmp.replace(path)
        actor=torch.jit.load(str(path)).eval();out=d/f'eval-{pct}';out.mkdir(exist_ok=True)
        rows=run_cases(actor,data,DEV,out,record=True);angles={}
        for k in DEV:
            with np.load(out/f'{k}.npz') as f:
                q=f['state'][:,:29]
                if pct==0:
                    with np.load(base/f'{k}.npz') as b:np.testing.assert_array_equal(f['state'],b['state'])
                angles[k]=axial(mj.MjModel.from_xml_path(str(out/f'{k}.xml')),q,f['ref'][:len(q)])
        atomic_json(out/'rows.json',rows);atomic_json(out/'metrics.json',{k:measure(out,k) for k in DEV})
        atomic_json(out/'axial-motion.json',angles)
        atomic_json(d/f'{pct}-sources.json',dict(parent_sha=digest(src),fit_sha=digest(fit),gains=w.tolist(),policy_sha=digest(path)))
        print(pct,[(k,rows[k]['steps'],round(a['pelvis_yaw']['gait_tracking_error_deg'],2),
                   round(a['shoulder_line_yaw']['gait_tracking_error_deg'],2),round(rows[k]['foot_slip_mean_m_s'],4)) for k,a in angles.items()],flush=True)


if __name__=='__main__':
    main()

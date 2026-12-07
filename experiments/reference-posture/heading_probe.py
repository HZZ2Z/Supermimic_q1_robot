"""Test pelvis heading feedback through the supporting hip's yaw joint."""
import argparse

import numpy as np
import torch
from torch.nn.functional import normalize

from axial_motion import measure as axial
from fit_contact_head import policy_inputs
from pole_task.physics_student import angle_delta
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,bundle,measure,run_cases
from start_height import measures
from support_height import support_features
from supermimic.robot import normalize_quat,quat_apply
import mujoco as mj


def relative_heading(h,g):
    up=normalize(-h[:,-1,47:50],dim=-1)[:,None,:]
    q=normalize_quat(g.reshape(-1,10,57)[:,:2,3:7])
    forward=torch.zeros_like(q[...,:3]);forward[...,0]=1
    ref=quat_apply(q,forward)
    cross=(torch.linalg.cross(forward,ref)*up).sum(-1)
    dot=(forward*ref).sum(-1)-(forward*up).sum(-1)*(ref*up).sum(-1)
    return torch.atan2(cross,dot)


class HeadingProbe(torch.nn.Module):
    def __init__(self,actor,gain,shift=0,allocation=1.):
        super().__init__()
        self.actor=actor;self.gain=gain;self.shift=shift;self.allocation=allocation

    def reset(self,seed=None):
        self.actor.reset(seed)

    def forward(self,h,g):
        action=self.actor(h,g)
        action[:,:12]=correct_heading(h,g,action[:,:12],self.actor.support_fit,self.gain,self.shift,
                                      self.actor.base.lower,self.actor.base.upper,self.allocation)
        return action


def correct_heading(h,g,legs,support,gain,shift,lower,upper,allocation=1.):
    heading=relative_heading(h,g)
    error=angle_delta(heading[:,0],(1-shift)*angle_delta(heading[:,1],heading[:,0]))
    p=(support_features(h)@support).sigmoid()
    share=torch.stack((p,1-p),1)
    if allocation!=1.:
        share=.5+allocation*(share-.5)
    delta=(-2*gain*error[:,None]*share).clamp(-.16,.16)
    ids=torch.tensor([2,8],device=legs.device)
    revised=(legs.index_select(1,ids)+delta).clamp(lower[ids],upper[ids])
    return legs.index_copy(1,ids,revised)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('gain',type=float,nargs='+')
    p.add_argument('--shift-frames',type=int,choices=range(-3,2),default=0)
    p.add_argument('--allocation',type=float,default=1.)
    args=p.parse_args()
    if not np.isfinite(args.gain).all(): p.error('Gains must be finite')
    if not 0<=args.allocation<=2 or (args.allocation!=1 and args.shift_frames):
        p.error('Test allocation between 0 and 2 at the original reference time')
    run=f'heading-phase-r51-{args.shift_frames}' if args.shift_frames else 'heading-r50'
    if args.allocation!=1: run=f'heading-allocation-r52-{args.allocation:g}'
    d=OUT/run;d.mkdir(exist_ok=True)
    source=OUT/'coronal-cross-r45/10100.pt'
    data=bundle(d);torch.set_num_threads(1)
    actor=NaturalActor(data,True).eval();actor.load_head(torch.load(source,weights_only=True))
    for name in DEV:
        with np.load(source.parent/'eval-10100'/f'{name}.npz') as f:
            q=torch.from_numpy(f['state'][:-1]);ref=torch.from_numpy(f['ref'][1:len(q)+1,3:7])
            h,g=policy_inputs(data,data[2][name],q)
        def yaw(quat):
            w,x,y,z=quat.unbind(-1)
            return torch.atan2(2*(x*y+w*z),w*w+x*x-y*y-z*z)
        exact=angle_delta(yaw(ref),yaw(q[:,3:7]))
        torch.testing.assert_close(relative_heading(h,g)[:,0],exact,atol=3e-6,rtol=1e-5)
    for gain in args.gain:
        out=d/f'eval-{gain:g}';out.mkdir(exist_ok=True)
        rows=run_cases(HeadingProbe(actor,gain,args.shift_frames,args.allocation).eval(),data,DEV,out,record=True)
        atomic_json(out/'rows.json',rows)
        atomic_json(out/'metrics.json',{k:measure(out,k) for k in DEV})
        headings={};height={}
        for name in DEV:
            model=mj.MjModel.from_xml_path(str(out/f'{name}.xml'))
            with np.load(out/f'{name}.npz') as f:
                if gain==0:
                    with np.load(source.parent/'eval-10100'/f'{name}.npz') as par:
                        np.testing.assert_array_equal(par['actions'],f['actions'])
                headings[name]=axial(model,f['state'][:,:29],f['ref'][:len(f['state'])])
                height[name]=measures(f['state'],f['ref'])
        atomic_json(out/'axial-motion.json',headings);atomic_json(out/'startup-height.json',height)
        print(gain,[(k,rows[k]['steps'],round(headings[k]['pelvis_yaw']['gait_tracking_error_deg'],2)) for k in DEV],flush=True)


if __name__=='__main__':
    main()

"""Track the horizontal shoulder line with a small waist-yaw correction."""
import mujoco as mj
import numpy as np
import torch
from torch import nn

from axial_motion import measure as axial,signals
from fit_contact_head import policy_inputs
from pole_task.physics_student import angle_delta
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,bundle,digest,measure,run_cases
from supermimic.robot import quat_apply


def line(roll,yaw):
    return torch.stack((-yaw.sin(),roll.cos()*yaw.cos(),roll.sin()*yaw.cos()),dim=-1)


def heading_errors(h,g):
    up=-h[:,-1,47:50]
    actual=line(h[:,-1,12],h[:,-1,13])[:,None,:]
    preview=g.reshape(-1,10,57)[:,:2]
    rotation=torch.nn.functional.normalize(preview[:,:,3:7],p=2.,dim=-1,eps=1e-8)
    target=quat_apply(rotation,line(preview[:,:,19],preview[:,:,20]))
    cross=(torch.linalg.cross(actual.expand_as(target),target)*up[:,None]).sum(-1)
    dot=(actual*target).sum(-1)-(actual*up[:,None]).sum(-1)*(target*up[:,None]).sum(-1)
    return torch.atan2(cross,dot)


class WaistYaw(nn.Module):
    def __init__(self,policy,gain,scale,low,high):
        super().__init__()
        self.policy=policy;self.gain=gain/scale
        self.low=float(low);self.high=float(high)

    @torch.jit.export
    def reset(self,seed:int=0):
        self.policy.reset(seed)

    def forward(self,h:torch.Tensor,g:torch.Tensor)->torch.Tensor:
        a=self.policy(h,g)
        e=heading_errors(h,g)
        current=angle_delta(e[:,0],angle_delta(e[:,1],e[:,0]))
        delta=(self.gain*current).clamp(-.10,.10)
        a[:,13]=(a[:,13]+delta).clamp(self.low,self.high)
        return a


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    d=OUT/'shoulder-heading-r93';d.mkdir(exist_ok=True)
    data=bundle(d);robot=data[0];base=NaturalActor(data,True).eval().base
    parent=OUT/'swing-clearance-r89/25-policy.pt';reference=parent.parent/'eval-25'
    for k in DEV:
        case=data[2][k];model=mj.MjModel.from_xml_path(str(reference/f'{k}.xml'))
        with np.load(reference/f'{k}.npz') as f:q=torch.from_numpy(f['state'][:-1])
        h,g=policy_inputs(data,case,q)
        a=signals(model,q[:,:29].numpy())[:,1];target=signals(model,case.qpos[1:1+len(q)])[:,1]
        expected=np.deg2rad(target-a)
        err=heading_errors(h,g)[:,0].numpy()
        np.testing.assert_allclose(np.arctan2(np.sin(err-expected),np.cos(err-expected)),0.,atol=2e-5)
    for ix,gain in [(0,0.),(10,.1),(25,.25),(40,.4)]:
        actor=torch.jit.script(WaistYaw(torch.jit.load(str(parent)),gain,robot.action_scale,base.lower[13],base.upper[13]).eval())
        dest=d/f'{ix}-policy.pt';tmp=dest.with_suffix('.tmp')
        actor.save(str(tmp));tmp.replace(dest)
        out=d/f'eval-{ix}';out.mkdir(exist_ok=True)
        rows=run_cases(torch.jit.load(str(dest)).eval(),data,DEV,out,record=True)
        angles={}
        for k in DEV:
            with np.load(out/f'{k}.npz') as f:
                if not gain:
                    with np.load(reference/f'{k}.npz') as prev:np.testing.assert_array_equal(f['state'],prev['state'])
                model=mj.MjModel.from_xml_path(str(out/f'{k}.xml'));q=f['state'][:,:29]
                angles[k]=axial(model,q,f['ref'][:len(q)])
        atomic_json(out/'rows.json',rows);atomic_json(out/'metrics.json',{k:measure(out,k) for k in DEV})
        atomic_json(out/'axial-motion.json',angles)
        atomic_json(d/f'{ix}-sources.json',dict(parent_sha=digest(parent),waist_yaw_gain=gain,policy_sha=digest(dest)))
        print(ix,[(k,round(v['shoulder_line_yaw']['gait_tracking_error_deg'],2),round(rows[k]['foot_slip_mean_m_s'],4))
                  for k,v in angles.items()],flush=True)


if __name__=='__main__':
    main()

"""Align a stance-hip heading adjustment with the world vertical in the robot frame."""
import argparse

import mujoco as mj
import numpy as np
import torch

from axial_motion import measure as axial_measure
from fit_contact_head import policy_inputs
from heading_probe import correct_heading
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,bundle,measure,run_cases
from supermimic.robot import quat_apply,quat_mul


class HipAxes(torch.nn.Module):
    def __init__(self,model,robot):
        super().__init__()
        names=[[f'{side}_hip_{joint}' for joint in ('pitch','roll','yaw')] for side in ('left','right')]
        bodies=np.array([[model.body(n+'_link').id for n in row] for row in names])
        joints=np.array([[model.joint(n+'_joint').id for n in row] for row in names])
        ix=[[robot.joint_names.index(n+'_joint') for n in row] for row in names]
        assert ix==[[0,1,2],[6,7,8]]
        self.joint_ids=joints
        self.register_buffer('fixed',torch.as_tensor(model.body_quat[bodies].copy(),dtype=torch.float32))
        self.register_buffer('axes',torch.as_tensor(model.jnt_axis[joints].copy(),dtype=torch.float32))
        self.register_buffer('zero',robot.default_q.flatten()[torch.tensor(ix)]-torch.tensor(model.qpos0[model.jnt_qposadr[joints]],dtype=torch.float32))

    def forward(self,h):
        pos=h[:,-1,[0,1,2,6,7,8]].reshape(-1,2,3)+self.zero
        frame=h.new_zeros((len(h),2,4));frame[:,:,0]=1
        axes=[]
        for j in range(3):
            frame=quat_mul(frame,self.fixed[None,:,j])
            local=self.axes[None,:,j].expand(len(h),-1,-1)
            axes.append(quat_apply(frame,local))
            if j<2:
                half=pos[:,:,j:j+1]/2
                frame=quat_mul(frame,torch.cat((half.cos(),local*half.sin()),-1))
        return torch.stack(axes,-1)


class VerticalHeading(torch.nn.Module):
    def __init__(self,actor,axes,amount):
        super().__init__()
        self.actor=actor;self.axes=axes;self.amount=amount

    def reset(self,seed=None):
        self.actor.reset(seed)

    def forward(self,h,g):
        u=self.actor(h,g)
        revised=correct_heading(h,g,u[:,:12],self.actor.support_fit,.5,0,
                                self.actor.base.lower,self.actor.base.upper,.5)
        yaw=(revised[:,[2,8]]-u[:,[2,8]])[:,:,None]
        basis=self.axes(h)
        up=-h[:,-1,47:50][:,None,:,None]
        transpose=basis.transpose(-1,-2)
        eye=torch.eye(3,dtype=h.dtype,device=h.device)
        solution=torch.linalg.solve(transpose@basis+.0025*eye,transpose@up).squeeze(-1)
        # Preserve the yaw-joint command itself in every branch of the comparison.
        comp=(solution[:,:,:2]/solution[:,:,2:].clamp_min(.25)).clamp(-.8,.8)
        ids=[0,1,6,7]
        revised[:,ids]=(revised[:,ids]+(self.amount*yaw*comp).flatten(1)).clamp(self.actor.base.lower[ids],self.actor.base.upper[ids])
        return torch.cat((revised,u[:,12:]),1)


def main():
    p=argparse.ArgumentParser();p.add_argument('amount',nargs='+',type=float);a=p.parse_args()
    if not np.isfinite(a.amount).all(): p.error('Compensation must be finite')
    torch.set_num_threads(1)
    d=OUT/'vertical-heading-r53';d.mkdir(exist_ok=True);data=bundle(d)
    source=OUT/'coronal-cross-r45/10100.pt'
    actor=NaturalActor(data,True).eval();actor.load_head(torch.load(source,weights_only=True))
    model=mj.MjModel.from_xml_path(str(source.parent/'eval-10100/straight.xml'))
    axes=HipAxes(model,data[0]);buf=mj.MjData(model)
    with np.load(source.parent/'eval-10100/straight.npz') as f:
        states=torch.from_numpy(f['state'][:-1])
    h,_=policy_inputs(data,data[2]['straight'],states)
    for i in range(0,len(states),11):
        buf.qpos[:]=states[i,:29].numpy();mj.mj_kinematics(model,buf)
        expected=(buf.xaxis[axes.joint_ids]@buf.body('pelvis').xmat.reshape(3,3)).transpose(0,2,1)
        np.testing.assert_allclose(axes(h[i:i+1])[0].numpy(),expected,atol=2e-5)
    for amount in a.amount:
        out=d/f'eval-{amount:g}';out.mkdir(exist_ok=True)
        rows=run_cases(VerticalHeading(actor,axes,amount).eval(),data,DEV,out,record=True)
        atomic_json(out/'rows.json',rows);atomic_json(out/'metrics.json',{k:measure(out,k) for k in DEV})
        axial={}
        for k in DEV:
            with np.load(out/f'{k}.npz') as f:
                if amount==0:
                    with np.load(OUT/'heading-allocation-r52-0.5/eval-0.5'/f'{k}.npz') as old:
                        np.testing.assert_array_equal(old['actions'],f['actions'])
                axial[k]=axial_measure(model,f['state'][:,:29],f['ref'][:len(f['state'])])
        atomic_json(out/'axial-motion.json',axial)
        print(amount,[(k,round(r['gait']['actual_roll_span_deg'],2),round(r['foot_slip_mean_m_s'],4)) for k,r in rows.items()],flush=True)


if __name__=='__main__':
    main()

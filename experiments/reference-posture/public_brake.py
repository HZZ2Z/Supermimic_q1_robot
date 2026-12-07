"""A causal reference-foot velocity target computed from the next public reference frame."""
import numpy as np
import torch
from scipy.spatial import ConvexHull
from torch import nn

from reference_support import sole_cloud
from supermimic.robot import normalize_quat,quat_apply,quat_inverse,quat_mul


class ReferenceBrake(nn.Module):
    def __init__(self,robot,relative_clearance=False):
        super().__init__()
        self.robot=robot
        self.relative_clearance=relative_clearance
        m=robot.model
        self.feet=[m.body(s+'_ankle_roll_link').id for s in ('left','right')]
        self.joints=[[m.joint(f'{s}_{joint}_joint').id for joint in ('hip_pitch','knee','ankle_pitch')] for s in ('left','right')]
        self.links=[m.jnt_bodyid[ids].tolist() for ids in self.joints]
        for side,b in enumerate(self.feet):
            vertices,radii=sole_cloud(m,b)
            parts=[]
            for r in np.unique(radii):
                ids=np.flatnonzero(radii==r)
                if len(ids)>4 and np.linalg.matrix_rank(vertices[ids]-vertices[ids].mean(0))==3:
                    ids=ids[ConvexHull(vertices[ids]).vertices]
                parts.extend(ids.tolist())
            self.register_buffer(f'cloud{side}',torch.from_numpy(vertices[parts]).float())
            self.register_buffer(f'radius{side}',torch.from_numpy(radii[parts]).float())

    def from_state(self,state):
        p,r,v,w=self.robot.kinematics(state)
        z=torch.zeros_like(state[:,:3]);z[:,2]=1.
        f=torch.zeros_like(z);f[:,0]=1.
        f=quat_apply(state[:,3:7],f)
        f=nn.functional.normalize(torch.cat((f[:,:2],torch.zeros_like(f[:,2:])),1),dim=1)
        lateral=torch.linalg.cross(z,f)
        feet=[]
        for side,(cloud,radius) in enumerate(((self.cloud0,self.radius0),(self.cloud1,self.radius1))):
            b=self.feet[side];ids=self.joints[side];links=self.links[side]
            up=quat_apply(quat_inverse(r[:,b]),z)
            ix=(up@cloud.T-radius).argmin(-1)
            local=cloud[ix]-radius[ix,None]*up
            offset=quat_apply(r[:,b],local)
            point=p[:,b]+offset
            speed=((v[:,b]+torch.linalg.cross(w[:,b],offset))*f).sum(1)
            axes=quat_apply(r[:,links],self.robot.joint_axis[ids].expand_as(p[:,links]))
            anchors=p[:,links]+quat_apply(r[:,links],self.robot.joint_anchor[ids].expand_as(p[:,links]))
            jac=torch.linalg.cross(axes,point[:,None]-anchors)
            a=torch.stack(((jac*f[:,None]).sum(-1),jac[:,:,2],.15*(axes*lateral[:,None]).sum(-1)),1)
            feet.append((point[:,2],speed,a))
        targets=[]
        for side,(height,speed,a) in enumerate(feet):
            gram=a.transpose(1,2)@a+.035**2*torch.eye(3,device=a.device,dtype=a.dtype)
            limit=2.;time_scale=.02
            rhs=-speed[:,None]*a[:,0]
            if self.relative_clearance:
                other,other_speed,_=feet[1-side]
                swing=((speed.abs()-.2)/.25).clamp(0,1)*((.45-other_speed.abs())/.2).clamp(0,1)
                lift=swing*(.012-(height-other)).clamp(0,.025)
                rhs=lift[:,None]*a[:,1]
                limit=.05;time_scale=1.
            dq=torch.linalg.solve(gram,rhs.unsqueeze(-1)).squeeze(-1)
            dq=dq*(limit/dq.abs().amax(1,keepdim=True).clamp_min(1e-9)).clamp_max(1.)
            targets.append(dq*(time_scale/self.robot.action_scale))
        return torch.stack(targets,1)

    def forward(self,h,g):
        up=-h[:,-1,47:50]
        tilt=normalize_quat(torch.stack((1+up[:,2],up[:,1],-up[:,0],torch.zeros_like(up[:,0])),1))
        ref=g[:,:57].clone()
        ref[:,:3]=0
        ref[:,3:7]=quat_mul(tilt,normalize_quat(g[:,3:7]))
        ref[:,7:29]=g[:,7:29]+self.robot.default_q
        ref[:,29:32]=quat_apply(tilt,3*g[:,29:32])
        ref[:,32:35]=quat_apply(tilt,3*g[:,32:35])
        ref[:,35:57]=10*g[:,35:57]
        return self.from_state(ref)


@torch.no_grad()
def verify_geometry(module,data):
    import mujoco as mj
    from fit_contact_head import policy_inputs
    from reference_brake import brake_direction
    from screen import DEV,OUT
    robot,motions,cases,_=data
    result={}
    for name in DEV:
        case=cases[name];q=case.qpos
        native,_=brake_direction(robot.model,q,.02,robot.action_scale,module.relative_clearance)
        native=native[:,:,[0,3,4]]
        vel=np.empty((len(q),robot.model.nv))
        for i in range(len(q)):
            lo=max(0,i-1);hi=min(len(q)-1,i+1)
            mj.mj_differentiatePos(robot.model,vel[i],(hi-lo)*.02,q[lo].astype(float),q[hi].astype(float))
        state=torch.as_tensor(np.column_stack((q,vel)),dtype=torch.float32)
        state[:,32:35]=quat_apply(state[:,3:7],state[:,32:35])
        diff=abs(module.from_state(state).numpy()-native)
        with np.load(OUT/f'waist-validated-r65/five/{name}.npz') as f:
            h,g=policy_inputs(data,case,torch.from_numpy(f['state'][:-1]))
        public=module(h,g).numpy()
        clip=next(i for i,c in enumerate(motions.cases) if c.identity==case.identity)
        frames=motions.sequence(torch.full((len(h),),clip),torch.arange(len(h)),torch.ones(1,dtype=torch.long))[:,0,:57]
        encoded=abs(public-module.from_state(frames).numpy())
        np.testing.assert_allclose(public,native[1:],atol=1e-5,rtol=1e-4)
        assert diff.max()<1e-5 and encoded.max()<1e-5
        result[name]=dict(native_rms=float(np.mean(diff**2)**.5),max_native=float(diff.max()),
                          public_rms=float(np.mean(encoded**2)**.5),max_public=float(encoded.max()),
                          public_vs_central_rms=float(np.mean((public-native[1:])**2)**.5))
    return result


class ObservedBrake(ReferenceBrake):
    def forward(self,h,goal,previous_goal):
        from public_velocity import root_delta
        frame=h[:,-1]
        up=-frame[:,47:50]
        tilt=normalize_quat(torch.stack((1+up[:,2],up[:,1],-up[:,0],torch.zeros_like(up[:,0])),1))
        state=frame.new_zeros((frame.shape[0],57))
        state[:,3:7]=tilt
        state[:,7:29]=self.robot.default_q+frame[:,:22]
        state[:,29:32]=quat_apply(tilt,root_delta(previous_goal,goal)/.02)
        state[:,32:35]=quat_apply(tilt,frame[:,44:47])
        state[:,35:57]=frame[:,22:44]
        return self.from_state(state)

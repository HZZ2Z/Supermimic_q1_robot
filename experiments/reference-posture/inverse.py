"""Floating-base inverse dynamics with unilateral, friction-limited support forces."""
import mujoco as mj
import numpy as np
from scipy.optimize import nnls

from pole_task.source_environment import source_pd_gains
from preview import PreviewController


class InverseController(PreviewController):
    def __init__(self, robot, xml, clearance):
        super().__init__(robot,xml,clearance=clearance)
        self.kp,self.kd = source_pd_gains(robot.joint_names)
        self.refdata = mj.MjData(self.model)

    def __call__(self, history, goal):
        obs = history[0,-1].numpy()
        g = goal[0].reshape(10,57).numpy().astype(float)
        q = self.state(obs,g)[:6]
        d,m = self.data,self.model
        cur = d.qpos.copy()
        v = d.qvel.copy()
        feet = []
        for pose in q:
            d.qpos[:] = pose
            mj.mj_kinematics(m,d)
            feet.append(d.geom_xpos[self.geom].copy())
        feet = np.array(feet)
        if self.clearance:
            self.place_feet(q,feet)
        d.qpos[:] = cur
        mj.mj_forward(m,d)
        n = m.nv
        M = np.empty((n,n))
        mj.mj_fullM(m,d,M)
        bias = d.qfrc_bias-d.qfrc_passive
        J, Jd, foot_v, ray = [],[],[],[]
        height = d.geom_xpos[self.geom,2]-self.radius
        for i,geom in enumerate(self.geom):
            pos = d.geom_xpos[geom].copy()
            pos[2] -= self.radius[i]
            body = m.geom_bodyid[geom]
            jp = np.empty((3,n))
            jt = np.empty_like(jp)
            mj.mj_jac(m,d,jp,None,pos,body)
            mj.mj_jacDot(m,d,jt,None,pos,body)
            J.append(jp)
            Jd.append(jt@v)
            foot_v.append(jp@v)
            if height[i] < .006:
                cone = np.array([[.50,-.50,0,0],[0,0,.50,-.50],[1,1,1,1]])
                ray.append(jp.T@cone)
        G = np.concatenate(ray,axis=1) if ray else np.empty((n,0))
        # Eliminate the six unactuated root equations exactly.
        T = np.zeros((n,22+G.shape[1]))
        T[6:,:22] = np.eye(22)
        T[:6] = np.linalg.solve(M[:6,:6],np.column_stack((-M[:6,6:],G[:6])))
        b = np.r_[np.linalg.solve(M[:6,:6],-bias[:6]),np.zeros(22)]
        dt=.02
        e,dv,v2 = (np.empty(n) for _ in range(3))
        mj.mj_differentiatePos(m,e,1.,cur,q[0])
        mj.mj_differentiatePos(m,dv,dt,q[0],q[1])
        mj.mj_differentiatePos(m,v2,dt,q[1],q[2])
        omega=np.r_[np.repeat(12.,3),np.repeat(17.,3),np.repeat(15.,12),np.repeat(20.,10)]
        acc = (v2-dv)/dt + omega**2*(e-dt*dv) + 1.75*omega*(dv-v)
        acc = acc.clip(-240,240)
        weight=np.r_[np.repeat(5.,3),np.repeat(1.65,3),np.repeat(.26,12),np.repeat(.15,10)]
        factors=[T*weight[:,None]]
        targets=[(acc-b)*weight]
        for side in range(2):
            ix=slice(4*side,4*side+4)
            slow = np.linalg.norm((feet[1,ix,:2]-feet[0,ix,:2]).mean(0)/dt)<.35
            for i in range(4*side,4*side+4):
                refv=(feet[1,i]-feet[0,i])/dt
                desired=220*(feet[0,i]-d.geom_xpos[self.geom[i]]-.02*refv)+24*(refv-foot_v[i])
                if slow and height[i]<.008:
                    desired = -foot_v[i]*32
                    desired[2] -= 800*(height[i]+.0005)
                factors.append((J[i]@T)*1.4)
                targets.append((desired-Jd[i]-J[i]@b)*1.4)
        A=np.vstack(factors)
        y=np.concatenate(targets)
        A0,A1=A[:,:22],A[:,22:]
        if G.shape[1]:
            # Project out unconstrained joint accelerations before solving for compressive forces.
            Q=np.linalg.qr(A0,mode='reduced')[0]
            Ar=A1-Q@(Q.T@A1)
            yr=y-Q@(Q.T@y)
            Ar=np.vstack([Ar,.012*np.eye(G.shape[1])])
            forces=nnls(Ar,np.r_[yr,np.zeros(G.shape[1])],maxiter=4*G.shape[1])[0]
        else:
            forces=np.zeros(0)
        aj=np.linalg.lstsq(A0,y-A1@forces,rcond=None)[0]
        qdd=T@np.r_[aj,forces]+b
        torque=(M@qdd+bias-G@forces)[6:]
        target=cur[7:] + (torque+self.kd*(v[6:]+.009*aj))/self.kp + .009*v[6:]
        return history.new_tensor(2*(target.clip(*self.limit)-self.zero))[None]

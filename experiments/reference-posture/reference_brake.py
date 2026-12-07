"""Estimate a three-joint reference velocity correction at the lowest shoe point."""
import mujoco as mj
import numpy as np

from reference_support import sole_cloud


def brake_direction(model,poses,dt,action_scale,relative_clearance=False):
    data=mj.MjData(model)
    feet=[model.body(side+'_ankle_roll_link').id for side in ('left','right')]
    clouds=[sole_cloud(model,b) for b in feet]
    joint_ids=[[model.joint(f'{side}_{j}_joint').id for j in ('hip_pitch','knee','ankle_pitch')] for side in ('left','right')]
    dofs=[model.jnt_dofadr[js] for js in joint_ids]
    jac=np.empty((3,model.nv));rot=np.empty_like(jac);v=np.empty(model.nv)
    result=np.zeros((len(poses),2,6));effect=np.zeros((len(poses),2,4))
    scale=np.broadcast_to(action_scale,(22,))
    for t,q in enumerate(poses):
        lo=max(t-1,0);hi=min(t+1,len(poses)-1)
        mj.mj_differentiatePos(model,v,(hi-lo)*dt,poses[lo].astype(float),poses[hi].astype(float))
        data.qpos[:]=q;mj.mj_kinematics(model,data);mj.mj_comPos(model,data)
        w,x,y,z=q[3:7]
        yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        forward=np.array([np.cos(yaw),np.sin(yaw),0.])
        lateral=np.array([-np.sin(yaw),np.cos(yaw),0.])
        foot_data=[]
        for i,b in enumerate(feet):
            cloud,radii=clouds[i];matrix=data.xmat[b].reshape(3,3)
            ix=np.argmin(cloud@matrix[2]-radii)
            point=data.xpos[b]+matrix@cloud[ix]-np.array([0.,0.,radii[ix]])
            mj.mj_jac(model,data,jac,rot,point,b)
            speed=forward@jac@v
            a=np.stack((forward@jac[:,dofs[i]],jac[2,dofs[i]],.15*lateral@rot[:,dofs[i]]))
            foot_data.append((point[2],speed,a))
        for i,(height,speed,a) in enumerate(foot_data):
            desired=np.array([-speed,0.,0.])
            limit=2.;time_scale=dt
            if relative_clearance:
                other,other_speed,_=foot_data[1-i]
                swing=np.clip((abs(speed)-.2)/.25,0.,1.)*np.clip((.45-abs(other_speed))/.2,0.,1.)
                lift=swing*np.clip(.012-(height-other),0.,.025)
                desired=np.array([0.,lift,0.])
                limit=.05;time_scale=1.
            # Damping also bounds the solution when a straight knee has little vertical leverage.
            dq=np.linalg.solve(a.T@a+.035**2*np.eye(3),a.T@desired)
            dq*=min(1.,limit/max(abs(dq).max(),1e-9))
            change=a@dq
            assert np.isfinite(dq).all() and np.linalg.norm(change-desired)<=np.linalg.norm(desired)+1e-8
            effect[t,i]=[lift,change[1],change[0],change[2]/.15] if relative_clearance else [speed,speed+change[0],change[1],change[2]/.15]
            result[t,i,[0,3,4]]=time_scale*dq/scale[np.array([0,3,4])+6*i]
    return result,effect

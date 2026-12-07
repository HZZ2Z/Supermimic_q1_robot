"""Receding-horizon whole-body tracking on a flat-plane Q1 dynamics model."""
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
from mujoco import rollout
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from make_labels import prediction_model
from motion_preview import Preview, rotation, wxyz
from pole_task import ROOT
from pole_task.source_training import digest
import json
from pole_task.data import CourseCase
from pole_task.source_environment import SourcePoleEnvironment


class PreviewController:
    def __init__(self, robot, xml, *, iterations=2, horizon=10, clearance=0., track=False, knots=2, load_weight=0.):
        self.tmp = TemporaryDirectory()
        path = Path(self.tmp.name)
        stub = CourseCase('plane', 'internal', np.array([[100,0],[102,0],[104,0]],np.float32),
                          np.tile(robot.model.qpos0,(31,1)), xml, 'plane')
        env = SourcePoleEnvironment(stub, path/'plane.xml', robot, seed=0)
        env.reset(0)
        self.model = prediction_model(env,path)
        self.load_weight = load_weight
        if load_weight:
            from ppo import loaded_foot_model
            self.model = loaded_foot_model(env,path,self.model)
        self.zero = env.zero
        self.data = mj.MjData(self.model)
        self.pool = rollout.Rollout(nthread=4)
        self.buffers = [mj.MjData(self.model) for _ in range(4)]
        self.iterations = iterations
        self.clearance = clearance
        self.track = track
        self.horizon = horizon
        self.geom = [i for i in range(self.model.ngeom) if self.model.geom(i).name.startswith('label_')]
        assert len(self.geom)==8 and 3 <= horizon <= 30
        forecast = ROOT/'outputs/scratch-B2400-comparison/training-motion-preview/preview.npz'
        meta = json.loads(forecast.with_name('fit.json').read_text())
        assert not meta['checkpoint_inputs'] and digest(forecast)==meta['model_sha256']
        with np.load(forecast) as weights:
            self.forecast = Preview(dict(weights))
        self.knots = knots
        t = np.linspace(0,1,horizon)
        self.basis = np.stack([np.interp(t,np.linspace(0,1,knots),row) for row in np.eye(knots)],axis=1)
        self.radius = self.model.geom_size[self.geom,0]
        self.dim = 12
        self.limit = self.model.jnt_range[1:].T
        self.reset()

    def close(self):
        self.pool.close()
        self.tmp.cleanup()

    def reset(self,seed=None):
        self.old = self.old_velocity = None
        self.correction = np.zeros(self.dim*self.knots)

    def state(self, obs, g):
        # Overlapping public previews identify the rigid transform since the last observation.
        up = -obs[47:50].astype(float)
        up /= np.linalg.norm(up)
        forward = np.array([1.,0,0])-up[0]*up
        forward /= np.linalg.norm(forward)
        r = Rotation.from_matrix(np.stack([forward,np.cross(up,forward),up]))
        if self.old is None:
            p = np.zeros(3)
            v = r.apply(3*g[0,29:32])
        else:
            old_goal,old_r,old_p = self.old
            r = old_r*rotation(old_goal[1,3:7])*rotation(g[0,3:7]).inv()
            delta = old_r.apply(old_goal[1,:3])-r.apply(g[0,:3])
            p = old_p + delta
            mean = delta/.02
            v = mean if self.old_velocity is None else 1.5*mean-.5*self.old_velocity
            self.old_velocity = mean
        joints = self.zero + obs[:22]
        self.data.qpos[:] = np.r_[p,wxyz(r),joints]
        mj.mj_kinematics(self.model,self.data)
        clearance = (self.data.geom_xpos[self.geom,2]-self.radius).min()
        # In stance, sole height anchors root height to within millimetres.
        p[2] -= clearance + .0005 if self.old is None else .30*np.clip(clearance+.0005,-.008,.008)
        poses = np.column_stack([p+r.apply(g[:,:3]), wxyz(r*rotation(g[:,3:7])), self.zero+g[:,7:29]])
        extension, _ = self.forecast.predict(poses)
        self.old = (g.copy(),r,p.copy())
        self.data.qpos[:] = np.r_[p,wxyz(r),joints]
        self.data.qvel[:] = np.r_[v,obs[44:47],obs[22:44]]
        return np.vstack([poses,extension])

    def place_feet(self, q, feet):
        # Some retargeted swing soles pass below the stationary support foot.
        # Infer stance from world foot speed, then solve leg IK for ground clearance.
        sole = feet.reshape(len(q),2,4,3)
        speed = np.linalg.norm(np.gradient(sole[:,:,:,:2].mean(2),.02,axis=0),axis=-1)
        swing = np.clip((speed-.12)/.85,0,1)
        heights = sole[:,:,:,2].min(2) - self.radius.reshape(2,4)[:,0]
        wanted = -.0005 + self.clearance*swing
        shift = np.where(swing < .2, wanted-heights, np.maximum(0,wanted-heights))
        jac = np.empty((3,self.model.nv))
        angular = np.empty_like(jac)
        residual = np.zeros(6)
        for t, pose in enumerate(q):
            self.data.qpos[:] = pose
            mj.mj_fwdPosition(self.model,self.data)
            for side in range(2):
                points = self.geom[side*4:side*4+4]
                body = self.model.geom_bodyid[points[0]]
                center = self.data.geom_xpos[points].mean(0)
                mj.mj_jac(self.model,self.data,jac,angular,center,body)
                cols = slice(6+side*6,12+side*6)
                j = np.vstack([jac[:,cols], .12*angular[:,cols]])
                residual[2] = np.clip(shift[t,side],-.04,.07)
                delta = np.linalg.solve(j.T@j+.0003*np.eye(6),j.T@residual)
                pose[7+side*6:13+side*6] += delta.clip(-.28,.28)
            pose[7:] = pose[7:].clip(*self.limit)
            self.data.qpos[:] = pose
            mj.mj_kinematics(self.model,self.data)
            feet[t] = self.data.geom_xpos[self.geom]

    def __call__(self, history, goal):
        assert history.shape==(1,10,78) and goal.shape==(1,570)
        g = goal[0].reshape(10,57).numpy().astype(float)
        q = self.state(history[0,-1].numpy(),g)[:self.horizon]
        initial = np.r_[0.,self.data.qpos,self.data.qvel][None]
        feet = []
        for pose in q:
            self.data.qpos[:] = pose
            mj.mj_kinematics(self.model,self.data)
            feet.append(self.data.geom_xpos[self.geom].copy())
        feet = np.array(feet)
        original = q.copy()
        if self.clearance:
            self.place_feet(q,feet)
        if self.track:
            # Track the original joint motion and use the ground-corrected sole targets separately.
            q[:,7:] = original[:,7:] + .18*(q[:,7:] - original[:,7:])
        dq = np.gradient(q, .02, axis=0)
        base = q[:,7:] + .018*dq[:,7:]
        knots = self.correction.reshape(self.knots,self.dim)
        knots[:-1] += (knots[1:] - knots[:-1]) * (self.knots-1)/(self.horizon-1)
        # Stabilize the torso relative to gravity with the waist, while the legs recover the pelvis.
        current_up = -history[0,-1,47:50].numpy()
        ref_up = rotation(q[:,3:7]).inv().apply([0.,0.,1.])
        current_roll = np.arctan2(current_up[1],current_up[2])
        ref_roll = np.arctan2(ref_up[:,1],ref_up[:,2])
        base[:,12] += np.clip(.85*(ref_roll-current_roll) - .032*(history[0,-1,44].item()-3*g[0,32]),-.25,.25)
        xyz_weight = [67,67,45] if self.track else [30,30,34]
        joint_weight = np.repeat([8.0 if self.track else 4.5,3.,.5],[12,2,8])
        def targets(c):
            u = np.broadcast_to(base,(len(c),*base.shape)).copy()
            u[:,:,:self.dim] += np.einsum('tk,bkj->btj',self.basis,c.reshape(-1,self.knots,self.dim))
            return np.clip(u,*self.limit)
        def residual(c):
            ctrl = np.repeat(targets(c),10,axis=1)
            states, sensors = self.pool.rollout(self.model,self.buffers,initial,ctrl)
            x = states[:,9::10,1:]
            measured = sensors[:,:,-32:-8] if self.load_weight else sensors[:,:,-24:]
            s = measured[:,9::10].reshape(len(c),self.horizon,8,3)
            rot = x[:,:,3:7]
            qr = q[:,3:7]
            dr = 2*(qr[:,:1]*rot[:,:,1:]-rot[:,:,:1]*qr[:,1:]-np.cross(qr[:,1:],rot[:,:,1:]))
            dr *= np.sign((qr*rot).sum(-1,keepdims=True))
            group = ((x[:,:,:3]-q[:,:3])*xyz_weight, dr*[26,17,10],
                     (x[:,:,29:32]-dq[:,:3])*[4.,4.,2.],
                     (x[:,:,32:35] - rotation(q[:,3:7]).inv().apply(self.old[1].apply(3*g[0,32:35])))*.45,
                     (x[:,:,7:29]-q[:,7:])*joint_weight,
                     ((s-feet)*([9,12,40] if self.track else [9,12,17])).reshape(len(c),self.horizon,-1),
                     (((s - measured[:,::10].reshape(s.shape))[:,:,:,:2]/.018)
                      *((.017-s[:,:,:,2]+self.radius)/.015).clip(0,1)[:,:,:,None]*2.4).reshape(len(c),self.horizon,-1))
            if self.load_weight:
                points = measured.reshape(len(c),self.horizon,10,2,4,3)
                force = sensors[:,:,-8:].reshape(len(c),self.horizon,10,2,4)
                # Compare three pairs of substeps, each with the load at its own instant.
                vel = (points[:,:,2::3,:,:,:2]-points[:,:,1::3,:,:,:2])/.002
                f = force[:,:,2::3]
                total = f.sum(-1)
                value = np.linalg.norm(vel,axis=-1)
                vs = (value*f).sum(-1)/(total+1.e-5)
                loaded = np.minimum(total/10.,1.)
                slip = np.sqrt(loaded)*(vs+.08*vs/(vs+.05))
                group += ((self.load_weight*slip).reshape(len(c),self.horizon,-1),)
            return np.column_stack((np.concatenate(group,axis=-1).reshape(len(c),-1)/np.sqrt(self.horizon),
                                    c*.35, (c-self.correction)*1.4))
        c = self.correction.copy()
        n = len(c)
        eye = np.eye(n)
        eps = .028
        for _ in range(self.iterations):
            err = residual(np.vstack([c,c+eps*eye,c-eps*eye]))
            j = (err[1:1+n]-err[1+n:]).T/(2*eps)
            step = np.linalg.solve(j.T@j + .50*eye,-j.T@err[0])
            step *= min(1., .22/max(np.max(abs(step)),1.e-8))
            proposals = (c + np.array([1.,.5,.2,0.])[:,None]*step).clip(-.65,.65)
            c = proposals[np.argmin(np.square(residual(proposals)).sum(axis=1))]
        self.correction = c
        return history.new_tensor((targets(c[None])[0,0]-self.zero)*2)[None]

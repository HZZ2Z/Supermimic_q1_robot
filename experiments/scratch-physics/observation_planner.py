"""Optional CPU policy using only the student's public history and ten-frame goal.

The neural policy proposes controls, the learned training-motion forecaster
extends the visible preview, and a local physics model refines the proposal.
No episode identifier, absolute course reference, simulator state or frame
number is supplied to the policy.
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import mujoco
from mujoco import rollout
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from make_labels import PhysicsLabels
from motion_preview import Preview, rotation, wxyz
from pole_task import COURSE_ROOT
from pole_task.data import CourseCase
from pole_task.inference import load_pole_actor
from pole_task.source import source_robot_xml
from pole_task.source_environment import SourcePoleEnvironment
from pole_task.source_profile import SourcePoleRobot
from pole_task.source_training import digest


class ObservationPlanner:
    action_bound = 1.

    def __init__(self, checkpoint, preview, *, threads=3, stance_weight=.8, fraction_weight=0.):
        self.student, self.origin = load_pole_actor(checkpoint, "cpu")
        if self.origin.get("initialization") != "random":
            raise ValueError("Online planner requires a self-trained scratch policy")
        preview = Path(preview)
        provenance = json.loads((preview.parent/"fit.json").read_text())
        if provenance["checkpoint_inputs"] or digest(preview) != provenance["model_sha256"]:
            raise ValueError("Unverified motion forecaster")
        with np.load(preview,allow_pickle=False) as f:
            self.forecast = Preview(dict(f))
        self.tmp = TemporaryDirectory()
        path = Path(self.tmp.name)
        xml = source_robot_xml(COURSE_ROOT/"pole_task/source_manifest.json")
        robot = SourcePoleRobot(xml)
        neutral = np.tile(robot.model.qpos0,(31,1))
        # Plane and robot calibration only. No course model or course path is read at runtime.
        dummy = CourseCase("internal-plane","internal",np.array([[100.,0],[102.,0],[104.,0]],np.float32),
                           neutral,xml,"synthetic-neutral")
        self.env = SourcePoleEnvironment(dummy,path/"plane.xml",robot,seed=0)
        self.env.reset(0)
        self.workers = rollout.Rollout(nthread=threads)
        self.solver = PhysicsLabels(self.env,path,self.workers,threads,stance_weight,long_preview=True, fraction_weight=fraction_weight)
        self.refdata = mujoco.MjData(self.solver.model)
        self.times = []
        self.reset()

    def close(self):
        self.workers.close()
        self.tmp.cleanup()

    def reset(self,seed=None):
        self.env.reset(0)
        self.solver.start_episode()
        self.previous = None
        self.previous_mean_v = None
        self.pose = None
        self.frame = 0
        self.commands = None
        if hasattr(self.student,"reset"):
            self.student.reset(seed)

    def _estimate(self,obs,g):
        if self.previous is None:
            up=-obs[47:50].astype(float);up/=np.linalg.norm(up)
            forward=np.array([1.,0.,0.])-up[0]*up
            forward/=np.linalg.norm(forward)
            r=Rotation.from_matrix(np.stack([forward,np.cross(up,forward),up]))
            p=np.zeros(3)
            v=r.apply(3*g[0,29:32])
        else:
            # Both goal windows describe the same future root at old[1] and new[0].
            old_r,old_p=self.pose
            r=old_r*rotation(self.previous[1,3:7])*rotation(g[0,3:7]).inv()
            delta=old_r.apply(self.previous[1,:3])-r.apply(g[0,:3])
            p=old_p+delta
            mean_v=delta/.02
            v=mean_v if self.previous_mean_v is None else 1.5*mean_v-.5*self.previous_mean_v
            self.previous_mean_v=mean_v

        rel=r.apply(g[:,:3])
        visible=np.column_stack((p+rel,wxyz(r*rotation(g[:,3:7])),self.env.zero+g[:,7:29]))
        extension,height=self.forecast.predict(visible)
        predicted_pelvis_z=height-rel[-1,2]
        adjustment=predicted_pelvis_z if self.previous is None else .10*np.clip(predicted_pelvis_z-p[2],-.01,.01)
        p[2]+=adjustment;visible[:,2]+=adjustment;extension[:,2]+=adjustment
        self.pose=(r,p.copy());self.previous=g.copy()
        self.env.data.qpos[:]=np.r_[p,wxyz(r),self.env.zero+obs[:22]]
        self.env.data.qvel[:]=np.r_[v,obs[44:47],obs[22:44]]
        self.env.data.qacc_warmstart[:]=0
        self.env.data.time=self.frame*.02
        mujoco.mj_forward(self.env.model,self.env.data)
        return np.vstack((self.env.data.qpos,visible,extension)),r

    @torch.no_grad()
    def __call__(self,history,goal):
        if history.shape!=(1,10,78) or goal.shape!=(1,570):
            raise ValueError("Online policy expects one history and one goal per decision")
        started=time.perf_counter()
        obs=history[0,-1].cpu().numpy()
        g=goal[0].reshape(10,57).cpu().numpy()
        proposal=self.student(history.cpu(),goal.cpu())[0].numpy()
        q,r=self._estimate(obs,g)
        if self.frame%2==0:
            solver=self.solver
            solver.reference[:]=q
            solver.velocity[0]=self.env.data.qvel
            solver.velocity[1:11,:3]=r.apply(g[:,29:32]*3)
            solver.velocity[1:11,3:6]=rotation(q[1:11,3:7]).inv().apply(r.apply(g[:,32:35]*3))
            solver.velocity[1:11,6:]=g[:,35:57]*10
            for i in range(11,len(q)):
                lo=i-1;hi=min(i+1,len(q)-1)
                mujoco.mj_differentiatePos(solver.model,solver.velocity[i],(hi-lo)*.02,q[lo],q[hi])
            for i,pose in enumerate(q):
                self.refdata.qpos[:]=pose
                mujoco.mj_forward(solver.model,self.refdata)
                solver.feet[i]=self.refdata.sensordata[-24:]
            nominal=np.clip((q[1,7:19]-self.env.zero[:12])/.5,-1,1)
            first=solver.params.reshape(solver.knots,12)[0]
            first+=.15*(proposal[:12]-nominal-first)
            self.commands=solver.solve(0)
        command=.97*self.commands[self.frame%2]+.03*proposal
        self.frame+=1
        self.times.append(time.perf_counter()-started)
        return history.new_tensor(command.clip(-1,1))[None]

    def act(self,observation):
        h=torch.as_tensor(observation["history"],dtype=torch.float32)[None]
        g=torch.as_tensor(observation["goal"],dtype=torch.float32)[None]
        return self(h,g)[0].numpy()


def load(checkpoint, device="cpu"):
    """Factory for course_evaluation's module:factory custom policy interface."""
    if str(device) != "cpu":
        raise ValueError("The observation-only planning policy uses CPU MuJoCo")
    path = Path(checkpoint).expanduser().resolve()
    spec = json.loads(path.read_text())
    if spec.get("format") != "q1_public_observation_planner_v1":
        raise ValueError("Expected a locked student/planner descriptor")
    student = path.parent/spec["student"]
    preview = path.parent/spec["preview"]
    if digest(student) != spec["student_sha256"] or digest(preview) != spec["preview_sha256"]:
        raise ValueError("Locked student or preview weights changed")
    return ObservationPlanner(student,preview,threads=spec["threads"],stance_weight=spec["stance_weight"],
                              fraction_weight=spec.get("fraction_weight",0.))

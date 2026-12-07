"""Track the material point that first loads the floor backwards through swing."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np

from pole_task.source_environment import SourcePoleEnvironment
from screen import OUT, atomic_json, bundle


class LandingTrace(SourcePoleEnvironment):
    def _record_foot_contacts(self, velocity):
        super()._record_foot_contacts(velocity)
        if not hasattr(self, 'samples'):
            self.samples=[]
            self.bodies=[self.model.body(side+'_ankle_roll_link').id for side in ('left','right')]
            self.jac=np.empty((2,3,self.model.nv))
        points=np.zeros((2,3))
        peak=np.zeros(2)
        for idx,c in enumerate(self.data.contact):
            a,b=c.geom
            foot=self._foot_by_geom.get(b if a in self._floor_ids else a if b in self._floor_ids else -1)
            if foot is None or c.efc_address<0:
                continue
            mj.mj_contactForce(self.model,self.data,idx,self._contact_force)
            load=self._contact_force[0]
            if load>peak[foot]:
                peak[foot]=load
                body=self.bodies[foot]
                rot=self.data.xmat[body].reshape(3,3)
                points[foot]=rot.T@(c.pos-self.data.xpos[body])
        samples=[]
        for foot,body in enumerate(self.bodies):
            mj.mj_jacBody(self.model,self.data,self.jac[0],self.jac[1],body)
            samples.append((self.data.xmat[body].reshape(3,3).copy(), self.jac[0]@velocity,
                            self.jac[1]@velocity, points[foot]))
        self.samples.append(samples)


def analyze(directory,data,scratch):
    name='left_turn'
    env=LandingTrace(data[2][name],scratch/'trace.xml',data[0],seed=20261105)
    with np.load(directory/f'{name}.npz') as f:
        q=f['state'];actions=f['actions'];reference=f['ref']
    np.testing.assert_array_equal(env.reset(0),q[0])
    for i,a in enumerate(actions):
        s,_=env.step(a)
        np.testing.assert_array_equal(s,q[i+1])
    return analyze_contacts(env,reference)


def analyze_contacts(env,reference):
    contacts=np.array(env._foot_contact_samples)
    dt=env.model.opt.timestep
    gap=round(.02/dt)
    events=[]
    for foot in range(2):
        loaded=contacts[:,foot,0].astype(bool)
        for t in np.flatnonzero(loaded & ~np.r_[False,loaded[:-1]]):
            if t<2*gap or t+gap>=len(loaded) or loaded[t-gap-1:t].any():
                continue
            point=env.samples[t][foot][3]
            path=[]
            components=[]
            w,x,y,z=reference[t//env.decimation,3:7]
            yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
            # Use the heading at touchdown for all four samples of the same material point.
            axes=np.array([[np.cos(yaw),np.sin(yaw)],[-np.sin(yaw),np.cos(yaw)]])
            for lag in (2*gap,gap,gap//2,0):
                rot,linear,angular,_=env.samples[t-lag][foot]
                velocity=(linear+np.cross(angular,rot@point))[:2]
                components.append((axes@velocity).tolist())
                path.append(np.linalg.norm(velocity))
            np.testing.assert_allclose(np.linalg.norm(components,axis=1),path,atol=1e-8)
            window=contacts[t:t+gap,foot]
            events.append(dict(foot=foot,t=t*dt,point_speed_m_s=path,forward_left_m_s=components,
                               slip_first20_m_s=float(window[:,1].sum()/window[:,0].sum())))
    assert len(events)>0
    return dict(events=events,lags_ms=[-40,-20,-10,0],
                mean_material_speed=np.mean([e['point_speed_m_s'] for e in events],0).tolist(),
                mean_initial_slip=float(np.mean([e['slip_first20_m_s'] for e in events])))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directories',type=Path,nargs='+')
    args=p.parse_args()
    dest=OUT/'slip-speed-comparisons'
    data=bundle(dest)
    with TemporaryDirectory(dir=dest) as tmp:
        for d in args.directories:
            report=analyze(d,data,Path(tmp))
            atomic_json(d/'left-turn-approach.json',report)
            print(d.parent.name,d.name,len(report['events']),np.round(report['mean_material_speed'],3),round(report['mean_initial_slip'],3))

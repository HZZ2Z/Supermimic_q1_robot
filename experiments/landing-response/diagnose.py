"""Replay recorded actions through the actual 2 ms course plant and branch from matched states."""
import json
from pathlib import Path
import sys
import mujoco as mj
import numpy as np
import torch
from scipy.signal import butter,sosfiltfilt,find_peaks

from pole_task import ROOT, COURSE_ROOT
from pole_task.source_environment import SourcePoleEnvironment
from pole_task.source_playback import load_course_bundle
from pole_task.source_training import atomic_json,digest
sys.path.insert(0,str(ROOT/'experiments/contralateral-arm'))
from compare import PARENT
OUT=ROOT/'outputs/landing-response-1205'
BASE=ROOT/'outputs/arm-coordination-1205/g0.00'
ROUTES=('straight','nominal-01')


def high(x,fs=500):
    return sosfiltfilt(butter(4,4,fs=fs,btype='highpass',output='sos'),x,axis=0)


class Recorded(SourcePoleEnvironment):
    def _record_foot_contacts(self,qvel_before):
        force=np.zeros(2)
        for j,c in enumerate(self.data.contact):
            g1,g2=c.geom
            foot=self._foot_by_geom.get(g2 if g1 in self._floor_ids else g1 if g2 in self._floor_ids else -1)
            if foot is not None and c.efc_address>=0:
                mj.mj_contactForce(self.model,self.data,j,self._contact_force)
                force[foot]+=max(0.,self._contact_force[0])
        # MuJoCo contacts and xmat both describe the pre-integration instant.
        mat=self.data.body('head_link').xmat.reshape(3,3)
        roll=np.rad2deg(np.arctan2(mat[2,1],mat[2,2]))
        shoulder=100*(self.data.body('left_shoulder_pitch_link').xpos[2]-self.data.body('right_shoulder_pitch_link').xpos[2])
        self.log.append([*force,roll,shoulder,*self.data.qfrc_actuator[6:18]])


def landings(force):
    events=[]
    for foot in range(2):
        last=-1000
        for i in range(30,len(force)-8):
            if (i-last>=70 and np.max(force[i-30:i,foot])<10 and
                np.min(force[i:i+4,foot])>=10):
                events.append((i,foot))
                last=i
    return sorted(events)


def replay(case, bundle):
    robot,_,cases,_=bundle
    case_obj=cases[case]
    env=Recorded(case_obj,OUT/f'{case}.xml',robot,seed=20261103)
    d=np.load(BASE/f'{case}.npz')
    actions,states=d['actions'],d['state']
    env.log=[];env.reset(0)
    spec=mj.mjtState.mjSTATE_INTEGRATION
    snapshots=[]
    for i,a in enumerate(actions):
        saved=np.empty(mj.mj_stateSize(env.model,spec))
        mj.mj_getState(env.model,env.data,saved,spec);snapshots.append(saved)
        new,_=env.step(a)
        np.testing.assert_array_equal(new,states[i+1])
    raw=np.asarray(env.log)
    force,head,shoulder=raw[:,:2],raw[:,2],raw[:,3]
    head_hp=high(head); shoulder_hp=high(shoulder)
    events=landings(force)
    assert events
    magnitude=np.abs(head_hp)
    peaks=find_peaks(magnitude,distance=160)[0]
    peaks=[i for i in peaks if 250<=i<len(force)-250]
    peaks=sorted(peaks,key=lambda i:magnitude[i],reverse=True)
    chosen=[];used=set()
    for peak in peaks:
        event=min(events,key=lambda e:abs(e[0]-peak))
        if event not in used:
            chosen.append((int(peak),*event));used.add(event)
        if len(chosen)==3:break
    # Only the leg command high-frequency component is removed; upper-body commands are identical.
    smooth=actions.copy()
    smooth[:,:12]-=high(actions[:,:12],50)
    command_hp=high(np.rad2deg(.5*actions[:,:12]),50)
    names=[env.model.joint(env.model.actuator_trnid[i,0]).name for i in range(12)]
    np.savez_compressed(OUT/f'{case}-aligned.npz',substep=raw,act=actions,head_hp=head_hp,shoulder_hp=shoulder_hp,
                        command_hp=command_hp,touchdown=events,selected=chosen,names=names)
    records=[]
    for peak,landing,foot in chosen:
        k=max(0,min(peak,landing)//10-4)
        end=min(len(actions),(max(peak,landing)+200)//10)
        outputs={}
        for mode in ('same','smooth_command','soft_contact','both','hip_roll','ankle_roll','knees','hip_pitch','left_hip_roll','right_hip_roll'):
            env.reset(0)
            mj.mj_setState(env.model,env.data,snapshots[k],spec)
            env.last_action[:]=actions[k-1]
            env.action[:]=actions[k-1];env.frame=k;env.steps=k;env.log=[]
            old=env.model.geom_solref[env.floor_geoms].copy()
            if mode in ('soft_contact','both'):
                assert np.all(old[:,0]>0)
                env.model.geom_solref[env.floor_geoms,0]=old[:,0]*2
            for j in range(k,end):
                a=actions[j].copy()
                if mode in ('smooth_command','both'):
                    a+=min(1.,(j-k+1)/2)*(smooth[j]-a)
                if mode in ('hip_roll','ankle_roll','knees','hip_pitch','left_hip_roll','right_hip_roll'):
                    indices={'hip_roll':[1,7],'ankle_roll':[5,11],'knees':[3,9],'hip_pitch':[0,6],'left_hip_roll':[1],'right_hip_roll':[7]}[mode]
                    a[indices]+=min(1.,(j-k+1)/2)*(smooth[j,indices]-a[indices])
                env.step(a)
            y=np.asarray(env.log)
            env.model.geom_solref[env.floor_geoms]=old
            if mode=='same':np.testing.assert_allclose(y,raw[10*k:10*end],atol=1e-7,rtol=1e-6)
            # Identical prefix, then 400 ms tail to limit zero-phase edge effects.
            vals=np.concatenate((raw[:10*k,2],y[:,2]))
            filtered=high(vals)
            z=filtered[landing:landing+80]
            around_peak=filtered[peak-20:peak+21]
            outputs[mode]=dict(peak_window_rms=float(np.sqrt(np.mean(around_peak**2))),head_rms_deg=float(np.sqrt(np.mean(z*z))),
                               peak_load_N=float(y[landing-10*k:landing-10*k+40,foot].max()))
        center=landing//10
        sl=slice(max(0,center-3),center+4)
        ix=np.unravel_index(np.abs(command_hp[sl]).argmax(),command_hp[sl].shape)
        records.append(dict(t_peak=peak*.002,t_land=landing*.002,foot=('L','R')[foot],
                            lag_ms=(peak-landing)*2,head_deg=head_hp[peak],shoulder_cm=shoulder_hp[peak],
                            cmd_joint=names[ix[1]],cmd_deg=command_hp[sl][ix],
                            cmd_lag_ms=int(((sl.start+ix[0])*10-landing)*2),intervention=outputs))
    return dict(events=len(events),case=case,records=records)


if __name__=='__main__':
    torch.set_num_threads(1)
    assert digest(PARENT)=='7aade30cc808f412247b17c3388ee96003cf3034d64736db778ed99efb776635'
    bundle=load_course_bundle(COURSE_ROOT/'pole_task/config.json',OUT/'refs',cache_dir=OUT/'cache')
    report=[replay(c,bundle) for c in ROUTES]
    atomic_json(OUT/'events.json',report)
    for r in report:
        for e in r['records']:
            print(r['case'],round(e['t_land'],3),e['lag_ms'],[(k,round(v['head_rms_deg'],3),round(v['peak_load_N'])) for k,v in e['intervention'].items()])

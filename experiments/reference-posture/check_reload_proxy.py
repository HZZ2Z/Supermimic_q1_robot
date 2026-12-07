"""Compare the causal training sensor signal with the replay's scored contact phases."""
from pathlib import Path
from tempfile import TemporaryDirectory

from mujoco import MjData, rollout
import numpy as np
from scipy.spatial.transform import Rotation

from pole_task.source_environment import SourcePoleEnvironment
from make_labels import prediction_model
from ppo import loaded_foot_model, loaded_slip
from reload_slip import ReloadSlip
from foot_wrenches import instrument, measured
from approach_cost import ApproachCost
from screen import OUT, atomic_json, bundle
from search import read


def main():
    robot,_,cases,_=bundle(OUT)
    out=OUT/'slip-speed-comparisons'
    out.mkdir(exist_ok=True)
    result={}
    with TemporaryDirectory(dir=out) as tmp:
        scratch=Path(tmp)
        for name in ('straight','left_turn'):
            env=SourcePoleEnvironment(cases[name],scratch/f'{name}.xml',robot,seed=0)
            env.reset(0)
            model=loaded_foot_model(env,scratch,prediction_model(env,scratch))
            model=instrument(scratch,name,model,positions=True)
            src=OUT/'final/five'
            with np.load(src/f'{name}.npz') as f:
                states=f['state'][:-1]; act=f['actions']
            v=states[:,29:57].copy()
            v[:,3:6]=Rotation.from_quat(states[:,3:7],scalar_first=True).inv().apply(v[:,3:6])
            initial=np.column_stack([np.zeros(len(v)),states[:,:29],v])
            ctrl=np.repeat((env.zero+env.action_scale*act)[:,None],env.decimation,axis=1)
            _,sensors=rollout.rollout(model,MjData(model),initial,ctrl)
            approach=ApproachCost(1,env.model.opt.timestep)
            arrivals={}
            tracker=ReloadSlip(1,env.model.opt.timestep)
            solver_tracker=ReloadSlip(1,env.model.opt.timestep)
            solver_cost=0.; solver_n=0; solver=[]; solver_speeds=[]
            cost=0.; contact_samples=0
            exact=[]; proxy=[]
            for tick,(command,frame) in enumerate(zip(act,sensors)):
                mask,velocity=measured(frame[None])
                approach.measure(frame[None],mask)
                arrivals.update({(tick*env.decimation+t,foot):speed for _,foot,t,speed in approach.events})
                solver.extend(mask[0]); solver_speeds.extend(velocity[0]); solver_n+=mask.sum()
                solver_cost+=solver_tracker.contribution(mask,velocity).item()*mask.sum()
                env.step(command)
                exact.extend(np.asarray(env._foot_contact_samples[-env.decimation:])[:,:,0].astype(bool))
                proxy.extend(frame[:,-8:].reshape(len(frame),2,4).sum(-1)>10)
                loaded=(frame[:,-8:].reshape(len(frame),2,4).sum(-1)>10).sum()
                cost+=tracker.measure(frame[None]).item()*loaded
                contact_samples+=loaded
            original=read(src/'rows.json')[name]
            reload=original['foot_slip_phases']['sustained_continuity']['reloading']
            result[name]=dict(causal_proxy_contribution_m_s=cost/contact_samples,
                              scored_reload_contribution_m_s=reload['slip_mean_m_s']*reload['loaded_time_fraction'])
            from pole_task.foot_contact import foot_slip_phase_metrics
            for key,mask in [('exact',exact),('proxy',proxy),('solver',solver)]:
                array=np.zeros((len(mask),2,4));array[:,:,0]=mask
                if key=='solver':
                    array[:,:,1]=array[:,:,0]*np.asarray(solver_speeds)
                phase=foot_slip_phase_metrics(array,env.model.opt.timestep)['sustained_continuity']
                if key=='solver':
                    term=phase['reloading']
                    result[name]['solver_offline_contribution_m_s']=term['slip_mean_m_s']*term['loaded_time_fraction']
                    np.testing.assert_allclose(result[name]['solver_offline_contribution_m_s'],result[name]['scored_reload_contribution_m_s'],rtol=.015,atol=.0002)
                result[name][key+'_events']=phase['reloading_events_by_foot']
            result[name]['load_agreement']=float((np.asarray(proxy)==np.asarray(exact)).mean())
            old_command_speed,_=loaded_slip(sensors,env.model.opt.timestep)
            force_mask,force_speed=measured(sensors)
            new_command_speed=(force_mask*force_speed).sum((1,2))/force_mask.sum((1,2)).clip(1)
            result[name]['legacy_mean_of_step_speeds_m_s']=float(old_command_speed.mean())
            result[name]['solver_mean_of_step_speeds_m_s']=float(new_command_speed.mean())
            result[name]['solver_load_agreement']=float((np.asarray(solver)==np.asarray(exact)).mean())
            result[name]['solver_contribution_m_s']=solver_cost/max(solver_n,1)
            audit=src/'left-turn-approach.json'
            if name=='left_turn':
                events=read(audit)['events']
                wanted={(round(e['t']/env.model.opt.timestep),e['foot']):e['point_speed_m_s'][1] for e in events}
                assert set(wanted)<=set(arrivals)
                errors=np.array([arrivals[k]-v for k,v in wanted.items()])
                result[name]['arrival_point_speed_events']=len(errors)
                result[name]['arrival_point_speed_rmse_m_s']=float(np.sqrt(np.mean(errors**2)))
                assert result[name]['arrival_point_speed_rmse_m_s']<.06
            assert result[name]['solver_events']==result[name]['exact_events']
            assert result[name]['solver_load_agreement']>.999
            assert np.isfinite(cost) and cost>=0 and contact_samples>0
    atomic_json(out/'reload-proxy.json',result)
    print(result)


if __name__=='__main__':
    main()

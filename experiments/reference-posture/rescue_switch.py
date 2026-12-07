"""Test whether another student policy can recover from an identical failing prefix."""
import numpy as np
import torch

from pole_task.source_runtime import run_source_episode
from refine import NaturalActor
from screen import OUT,atomic_json,bundle,digest
from search import read
from start_offset import OffsetEnvironment


class ReplayPrefix:
    def __init__(self,actions,cut,expert):
        self.actions=actions;self.cut=cut;self.expert=expert

    def reset(self,seed=None):
        self.step=0
        self.expert.reset(seed)

    def __call__(self,h,g):
        t=self.step;self.step+=1
        return self.actions[t:t+1] if t<self.cut else self.expert(h,g)


def main():
    torch.set_num_threads(1)
    d=OUT/'right-rescue-r58';d.mkdir(exist_ok=True)
    src=OUT/'right-recovery-r56-805101-40'
    origin=read(src/'origins.json');failed=[r for r in origin['runs'] if not r['success']]
    assert failed and all(r['fall'] for r in failed)
    data=bundle(d);robot,motions,cases,_=data;case=cases['right_turn']
    clip=next(i for i,c in enumerate(motions.cases) if c.identity==case.identity)
    donors={'R52':'balanced-heading-r52/50.pt','R42':'coronal-search-r42/100.pt',
            'R56':'right-ppo-r56-hard/1250225.pt'}
    key=dict(training=digest(src/'origins.json'),donors={k:digest(OUT/v) for k,v in donors.items()})
    log=d/'switches.json';out=read(log) if log.exists() else dict(key=key,trials={})
    assert out['key']==key
    for label,head in donors.items():
        expert=NaturalActor(data,True).eval();expert.load_head(torch.load(OUT/head,weights_only=True))
        for row in failed:
            seed=row['seed'];file=src/f'{seed}.npz';assert digest(file)==row['trace_sha256']
            with np.load(file) as f:state=f['state']
            actions=torch.from_numpy(state[1:,57:79].copy())
            for cut in (0,max(1,row['steps']-48),max(1,row['steps']-24)):
                index=f'{label}-{seed}-{cut}'
                if index in out['trials']:continue
                policy=ReplayPrefix(actions,cut,expert);policy.reset(seed)
                xml=d/'right_turn.xml'
                env=OffsetEnvironment(case,xml,robot,seed=seed,offset_xy=np.array(row['xy']),yaw_deg=row['yaw_deg'])
                ep=run_source_episode(policy,robot,motions,case,clip,xml,start_frame=0,seed=seed,environment=env)
                np.testing.assert_array_equal(ep.states[:cut+1],state[:cut+1])
                result=dict(donor=label,seed=seed,switch_frame=cut,original_steps=row['steps'],steps=ep.steps,
                            success=ep.result['route_success'],fall=ep.result['fall'],collision=ep.result['pole_collision'],
                            slip_m_s=ep.result['foot_slip_mean_m_s'])
                if result['success']:
                    path=d/f'{index}.npz';np.savez_compressed(path,state=ep.states,actions=ep.actions)
                    result['trace_sha256']=digest(path)
                out['trials'][index]=result;atomic_json(log,out)
        matches=[r for r in out['trials'].values() if r['donor']==label]
        print(label,sum(r['success'] for r in matches),'/',len(matches),flush=True)


if __name__=='__main__':
    main()

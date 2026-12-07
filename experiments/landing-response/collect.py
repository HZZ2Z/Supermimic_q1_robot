"""Supervise a causal two-hip predictor from the student's own perturbed rollouts."""
from search import *
from scipy.signal import butter,sosfiltfilt
from start_offset import OffsetEnvironment,draw_offsets
from pole_task.source_runtime import run_source_episode
from pole_task.physics_student import hip_preview_features

class Collect:
    def __init__(self,actor):
        self.actor=actor
        self.x=[]

    def __call__(self,history,goal):
        action=self.actor(history,goal)
        self.x.append(hip_preview_features(history,goal,action[:,:12])[0].numpy().copy())
        return action

    def reset(self,seed):
        self.actor.reset(seed)
        self.x=[]


def collect(case):
    torch.set_num_threads(1)
    d=OUT/'self-labels'/case;d.mkdir(parents=True,exist_ok=True)
    data=bundle(d)
    robot,motions,cases,_=data
    c=cases[case];clip=next(i for i,v in enumerate(motions.cases) if v.identity==c.identity)
    actor,_=load_pole_actor(PARENT,'cpu')
    recorder=Collect(actor)
    for seed in range(46000,46007):
        xy,yaw=draw_offsets(np.random.default_rng(seed),1)
        scale=0 if seed==46000 else 1
        env=OffsetEnvironment(c,d/'rollout.xml',robot,seed=seed,offset_xy=xy[0]*scale,yaw_deg=yaw[0]*scale)
        ep=run_source_episode(recorder,robot,motions,c,clip,d/'rollout.xml',start_frame=0,seed=seed,environment=env)
        actions=ep.actions[:,[1,7]]
        if len(actions)<80:continue
        target=sosfiltfilt(butter(4,4,fs=50.,output='sos'),actions,axis=0)
        np.savez_compressed(d/f'{seed}.npz',x=np.stack(recorder.x)[15:-15],target=target[15:-15],raw=actions[15:-15],seed=seed)
        print(case,seed,len(actions),flush=True)


if __name__=='__main__':
    for c in sys.argv[1:]:collect(c)

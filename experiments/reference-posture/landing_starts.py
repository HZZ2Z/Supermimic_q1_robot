"""Revisit on-policy states 100 ms before a fast landing when the next episode starts."""
from collections import deque

import numpy as np


class LandingStarts:
    def __init__(self, clips, seed):
        self.bank=[deque(maxlen=96) for _ in clips]
        self.rng=np.random.default_rng(seed)
        self.captured=0
        self.restarted=0

    def observe(self,history,events):
        if len(history)<6:
            return
        state,clip,frame,action,obs=history[-6]
        _,current_clip,current_frame,_,_=history[-1]
        for env in {row for row,_,_,speed in events if speed>1.2}:
            if clip[env]!=current_clip[env] or frame[env]+5!=current_frame[env]:
                continue
            self.bank[clip[env]].append((state[env].copy(),frame[env],action[env].clone(),obs[env].clone()))
            self.captured+=1

    def restart(self,sim,ids,probability):
        for i in ids:
            choices=self.bank[sim.clip[i]]
            if choices and self.rng.random()<probability:
                state,frame,action,obs=choices[self.rng.integers(len(choices))]
                sim.state[i],sim.frame[i]=state,frame
                sim.previous[i],sim.history[i]=action,obs
                self.restarted+=1

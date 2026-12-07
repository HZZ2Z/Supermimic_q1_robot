"""At landing, measure the incoming speed of the same material point 20 ms earlier."""
import numpy as np

from foot_wrenches import WIDTH, SLOTS


def frame(markers):
    origin=markers[:,0,:]
    forward=markers[:,2,:]-origin
    forward=forward/np.linalg.norm(forward,axis=-1,keepdims=True)
    lateral=markers[:,1,:]-origin
    lateral-=forward*(forward*lateral).sum(-1,keepdims=True)
    lateral=lateral/np.linalg.norm(lateral,axis=-1,keepdims=True)
    return origin,np.stack((forward,lateral,np.cross(forward,lateral)),axis=1)


class ApproachCost:
    def __init__(self,count,dt):
        self.dt=dt
        self.lag=round(.020/dt)
        self.gap=np.zeros((count,2),dtype=int)
        self.buffer=np.zeros((count,self.lag+1,2,4,3))
        self.valid=np.zeros(count,dtype=int)

    def reset(self,done):
        self.gap[done]=0
        self.valid[done]=0

    def measure(self,sensors,loaded):
        count,steps=loaded.shape[:2]
        points=sensors[:,:,-32-WIDTH-6:-32-WIDTH].reshape(count,steps,2,3)
        markers=sensors[:,:,-32:-8].reshape(count,steps,2,4,3)
        history=np.concatenate((self.buffer,markers),axis=1)
        self.buffer[:]=history[:,-(self.lag+1):]
        penalties=np.zeros(count)
        self.events=[]
        self.impact_cost=np.zeros(count)
        for t in range(steps):
            new=loaded[:,t] & (self.gap>self.lag) & (self.valid[:,None]>self.lag)
            envs,feet=np.where(new)
            if len(envs):
                now=t+self.lag+1
                origin,axes=frame(history[envs,now,feet])
                local=np.einsum('nij,nj->ni',axes,points[envs,t,feet]-origin)
                trajectory=[]
                for sample in (now-self.lag-1,now-self.lag+1):
                    past,axes=frame(history[envs,sample,feet])
                    trajectory.append(past+np.einsum('ni,nij->nj',local,axes))
                speed=np.linalg.norm((trajectory[1]-trajectory[0])[:,:2],axis=-1)/(2*self.dt)
                slots=sensors[envs,t,-32-WIDTH:-32].reshape(-1,2,SLOTS,7)
                impact=slots[np.arange(len(feet)),feet,0,5:7]
                np.add.at(self.impact_cost,envs,np.linalg.norm(impact,axis=-1))
                np.add.at(penalties,envs,speed)
                self.events.extend(zip(envs.tolist(),feet.tolist(),[t]*len(envs),speed.tolist()))
            self.gap=np.where(loaded[:,t],0,np.minimum(self.gap+1,self.lag+1))
            self.valid=np.minimum(self.valid+1,self.lag+1)
        return penalties

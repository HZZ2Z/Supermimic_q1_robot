"""Causal 4 Hz torso roll-rate tracking cost. State is independent per environment."""
import numpy as np
from scipy.signal import butter, lfilter_zi


def torso_roll(q):
    # ZYX roll of pelvis * waist roll * waist yaw, from the upward gravity vector.
    w,x,y,z = q[:,3:7].T
    ux,uy,uz = 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)
    cr,sr = np.cos(q[:,19]),np.sin(q[:,19])
    cy,sy = np.cos(q[:,20]),np.sin(q[:,20])
    return np.arctan2(cy*(cr*uy+sr*uz)-sy*ux, cr*uz-sr*uy)


class RatePenalty:
    def __init__(self, cases, count):
        self.ref = [torso_roll(c.qpos.astype(float)) for c in cases]
        self.prev = np.zeros(count)
        self.z = np.zeros((2,count))
        self.first = np.ones(count,dtype=bool)
        self.b,self.a = butter(2,4.,fs=50.,btype='highpass')
        self.steady = lfilter_zi(self.b,self.a)

    def error(self,q,clips,frames):
        ref = np.empty(len(q))
        for i,angles in enumerate(self.ref):
            mask = clips==i
            ref[mask] = angles[frames[mask]]
        return torso_roll(q)-ref

    def reset(self, ids, q, clips, frames):
        self.prev[ids] = self.error(q,clips,frames)
        self.first[ids] = True

    def update(self,q,clips,frames):
        error = self.error(q,clips,frames)
        diff = error-self.prev
        rate = np.arctan2(np.sin(diff),np.cos(diff))/.02
        self.prev[:] = error
        self.z[:,self.first] = self.steady[:,None]*rate[self.first]
        self.first[:] = False
        hf = self.b[0]*rate+self.z[0]
        self.z[0] = self.b[1]*rate-self.a[1]*hf+self.z[1]
        self.z[1] = self.b[2]*rate-self.a[2]*hf
        return -np.expm1(-(hf/np.deg2rad(30.) )**2)

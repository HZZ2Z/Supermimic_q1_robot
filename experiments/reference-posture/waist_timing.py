"""Separate pelvis and waist contributions to measured head-roll tracking error."""
import argparse

import mujoco
import numpy as np
from scipy.signal import butter, sosfiltfilt

from pelvis_labels import angles
from screen import OUT, atomic_json, trace


def decompose(state, reference, model):
    # Average both replacement orders so nonlinear pelvis/waist coupling is shared.
    pelvis_pose = reference.copy()
    pelvis_pose[:,3:7] = state[:,3:7]
    waist_pose = reference.copy()
    waist_pose[:,19:21] = state[:,19:21]
    actual, target, pelvis, waist = [angles(q)[:,1].astype(float) for q in
                                     (state,reference,pelvis_pose,waist_pose)]
    np.testing.assert_allclose(actual,trace(state,reference,model)[:,0],atol=5e-5)
    np.testing.assert_allclose(target,trace(reference,reference,model)[:,0],atol=5e-5)
    pelvis_contribution = .5*((pelvis-target)+(actual-waist))
    waist_contribution = .5*((waist-target)+(actual-pelvis))
    np.testing.assert_allclose(pelvis_contribution+waist_contribution,actual-target)
    return np.column_stack((pelvis_contribution,waist_contribution))


def analyze(terms):
    summary = {}
    index = np.arange(25,len(terms)-25)
    for name, cut in [('above4',4.), ('4to8',(4.,8.)), ('8to20',(8.,20.))]:
        band = butter(4,cut,fs=50,btype='highpass' if name=='above4' else 'bandpass',output='sos')
        p,w = sosfiltfilt(band,terms,axis=0).T
        target = p[index]
        def rms(x):
            return float(np.sqrt(np.mean(x**2)))
        shifted = {k:rms(target+w[index+k]) for k in range(-4,5)}
        best = min(shifted,key=lambda lag:(shifted[lag],abs(lag)))
        now = w[index]
        summary[name] = dict(pelvis_deg=rms(target),waist_deg=rms(now),
                             correlation=float(np.corrcoef(target,now)[0,1]) if target.std() and now.std() else None,
                             combined_deg=shifted[0],
                             best_advance_frames=best,best_shifted_deg=shifted[best],
                             shifted_deg=shifted,least_squares_scale=float(-(target@now)/(now@now)) if now@now else None)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directories',nargs='+')
    args=p.parse_args()
    for name in args.directories:
        directory=OUT/name
        result={}
        for route in ('straight','nominal-01','left_turn','right_turn'):
            model=mujoco.MjModel.from_xml_path(str(directory/f'{route}.xml'))
            with np.load(directory/f'{route}.npz') as f:
                state=f['state'][:,:29]
                terms=decompose(state,f['ref'][:len(state)],model)
            result[route]=analyze(terms)
            s=result[route]['above4']
            print(name,route,*[s[k] if s[k] is None else round(s[k],4) for k in ('pelvis_deg','waist_deg','combined_deg','least_squares_scale','best_advance_frames','best_shifted_deg')])
        atomic_json(directory/'waist-timing.json',result)

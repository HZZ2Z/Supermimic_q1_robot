"""Fit six bounded tracking gains in equal-state closed-loop simulations."""
import json
import mujoco as mj
import numpy as np
import torch

from foot_wrenches import instrument
from height_search import evaluate, starts
from pole_task import COURSE_ROOT
from pole_task.source_playback import load_course_bundle
from ppo import ParallelCourse
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,digest
from supermimic.checkpoint import atomic_save


def main():
    d=OUT/'support-search-r31'
    d.mkdir(exist_ok=True)
    cfg=json.loads((COURSE_ROOT/'pole_task/config-scratch-b.json').read_text())
    cfg['evaluation_case_ids']=[]
    atomic_json(d/'train-config.json',cfg)
    data=load_course_bundle(d/'train-config.json',d/'refs',cache_dir=d/'cache')
    assert set(data[2])==set(DEV)
    torch.set_num_threads(1)
    src=OUT/'waist-rate-r15/10.pt'
    blob=torch.load(src,weights_only=True)
    actor=NaturalActor(data,True).eval();actor.load_head(blob)
    support=torch.from_numpy(np.load(OUT/'support-height-r21/support.npy')).float()
    sim=ParallelCourse(*data[:3],d,22*len(DEV)*3,5,'cpu',force_slip=True)
    sim.models=[instrument(d,c.case_id,m) for c,m in zip(sim.cases,sim.models)]
    sim.buffers=[mj.MjData(sim.models[0]) for _ in sim.buffers]
    scenarios=starts(data,sim)
    # Six tracking channels are shared across left and right legs.
    center=np.array([1.,.5,.5,0.,.3,.3])
    rng=np.random.default_rng(512075)
    tested=[]
    keys=('legs','xy','slip','torso','pelvis','height')
    scales=np.array([.12,.15,.003,.10,.35,.06])
    try:
        for generation,radius in enumerate((.8,.6,.45,.30,.20,.12)):
            directions=np.vstack((np.eye(6),rng.normal(size=(4,6))))
            directions/=np.linalg.norm(directions,axis=1)[:,None]
            gains=np.vstack((np.zeros(6),center,center+radius*directions,center-radius*directions)).clip(0,2)
            metrics=evaluate(sim,actor,gains,support,scenarios,pose_feedback=True)
            obj=metrics['height'].mean(1)+.4*metrics['worst'].mean(1)+3.*metrics['slip'].mean(1)
            for key,scale in zip(keys,scales):
                over=(metrics[key]-metrics[key][0])/scale
                obj+=.16*np.maximum(0.,over-.5).mean(1)
            for i in range(len(gains)):
                tested.append(dict(generation=generation,gains=gains[i].tolist(),score=float(obj[i]),
                                   **{k:v[i].tolist() for k,v in metrics.items()}))
            ix=int(obj.argmin());center=gains[ix].copy()
            atomic_json(d/'search.json',dict(parent=digest(src),scenarios=[(s[0],s[1]) for s in scenarios],draws=tested))
            print(generation,center.round(2),round(metrics['height'][ix].mean(),3),round(metrics['slip'][ix].mean(),4),flush=True)
        for pct in (65,100):
            vec=torch.from_numpy(center*pct/100).float()
            atomic_save(dict(blob,support_fit=support,support_gains=vec),d/f'{pct}.pt')
            atomic_json(d/f'{pct}-sources.json',dict(parent_sha256=digest(src),search_sha256=digest(d/'search.json'),
                        support_sha256=digest(OUT/'support-height-r21/support.npy'),gains=vec.tolist()))
    finally:
        sim.workers.close()

if __name__=='__main__':
    main()

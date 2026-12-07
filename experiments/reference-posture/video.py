"""Render saved physical trajectories in sync with their unmodified reference."""
import argparse
from screen import OUT, PARENT, atomic_json, bundle,digest
from replay import render


def perturbed(candidate, baseline, name, seed):
    import numpy as np
    import torch
    from pole_task.source_runtime import run_source_episode
    from start_offset import OffsetEnvironment,draw_offsets
    out=candidate/'perturbed-replays'/f'{name}-{seed}';out.mkdir(parents=True,exist_ok=True)
    robot,motions,cases,_=bundle(out);case=cases[name]
    clip=next(i for i,c in enumerate(motions.cases) if c.identity==case.identity)
    xy,yaw=draw_offsets(np.random.default_rng(seed),1)
    rows={};torch.set_num_threads(1)
    for key,model in [('baseline',baseline),('candidate',candidate)]:
        run=out/key;run.mkdir(exist_ok=True)
        xml=run/f'{name}.xml'
        actor=torch.jit.load(str(model/'policy.pt'),map_location='cpu').eval()
        env=OffsetEnvironment(case,xml,robot,seed=seed,offset_xy=xy[0],yaw_deg=yaw[0])
        ep=run_source_episode(actor,robot,motions,case,clip,xml,start_frame=0,seed=seed,environment=env)
        np.savez_compressed(run/f'{name}.npz',state=ep.states,actions=ep.actions,ref=case.qpos)
        rows[key]=dict(sha256=digest(model/'policy.pt'),result=ep.result)
    end=1+min(r['result']['steps'] for r in rows.values())
    atomic_json(out/'comparison.json',dict(seed=seed,xy=xy[0].tolist(),yaw_deg=float(yaw[0]),shown_frames=end,runs=rows))
    return out,end


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('candidate')
    p.add_argument('case',choices=['straight','nominal-01','left_turn','right_turn'])
    p.add_argument('--side',action='store_true')
    p.add_argument('--compare-final',action='store_true')
    p.add_argument('--baseline-run')
    p.add_argument('--baseline-label')
    p.add_argument('--label')
    p.add_argument('--start-seed',type=int)
    a=p.parse_args()
    d=OUT/a.candidate
    output=d/('side' if a.side else 'replays')
    output.mkdir(exist_ok=True)
    new=d/'five';baseline=OUT/a.baseline_run/'five' if a.baseline_run else (OUT/'final/five' if a.compare_final else PARENT.parent/'five')
    bounds=None
    if a.start_seed is not None:
        if not a.baseline_run:p.error('A perturbed replay needs --baseline-run')
        output,end=perturbed(d,OUT/a.baseline_run,a.case,a.start_seed)
        new,baseline,bounds=output/'candidate',output/'baseline',(0,end)
    render(a.case,new,output=output,baseline=baseline,bounds=bounds,
           baseline_label=a.baseline_label or ('原全身跟踪' if a.compare_final else '原 0.45'),
           label=a.label or ('承重滑移微调' if a.compare_final else '全身参考跟踪'),azimuth_offset=108 if a.side else 202)

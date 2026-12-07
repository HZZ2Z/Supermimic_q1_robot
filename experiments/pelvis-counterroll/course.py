"""Run intact course-v3 episodes in three independent CPU workers."""
import sys
from pathlib import Path
from functools import partial
from multiprocessing import get_context

import torch
from course_evaluation import runner
from motion import OUT


def run_partition(args):
    out,i,plan=args
    torch.set_num_threads(1)
    directory=out/'course'/str(i)
    runner.load_course_bundle=partial(runner.load_course_bundle,cache_dir=directory/'cache')
    return runner.evaluate_pole(out/'candidate.pt',plan,device='cpu',output=directory/'evaluation.json')


if __name__=='__main__':
    out=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else OUT
    plan=runner.evaluation_plan(task='pole-weaving',episodes=40)
    with get_context('spawn').Pool(3) as pool:
        batches=pool.map(run_partition,[(out,i,part) for i,part in enumerate((plan[:14],plan[14:27],plan[27:]))])
    rows=[row for batch,_ in batches for row in batch]
    identity=batches[0][1]
    assert all(i==identity for _,i in batches)
    assert [r['seed'] for r in rows]==[p['seed'] for p in plan] and not any(r.get('status')=='invalid' for r in rows)
    report=runner.summarize(rows,task='pole-weaving',mode='self_assessment',checkpoint=identity)
    report.update(upstream_revision=runner.UPSTREAM_REVISION,config=dict(episodes=40,device='cpu',duration_s=None,position_jitter_m=.05,yaw_jitter_deg=5.))
    files=runner.write_reports(report,out/'course/evaluation.json')
    print(runner.format_console_report(report,*files))

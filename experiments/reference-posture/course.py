"""Run fixed or development starts through the unmodified upstream custom-policy runner."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from course_evaluation import runner
from course_evaluation.custom_policy import load_custom_policy
from course_evaluation.protocol import evaluation_plan

def evaluate_batches(checkpoint, output, items, identity, size):
    partial = output.with_suffix('.partial.json')
    key = dict(checkpoint=identity.identity, plan=items)
    report = []
    if partial.exists():
        saved = json.loads(partial.read_text())
        if saved['key'] != key:
            raise ValueError(f'Incompatible partial evaluation: {partial}')
        report = saved['rows']
    def validate(rows, plan):
        assert len(rows) == len(plan)
        for row, case in zip(rows, plan):
            assert row['checkpoint'] == identity.identity and row.get('status') != 'invalid'
            assert all(row[k] == case[k] for k in ('seed', 'case_id', 'episode'))
            assert all(row['initial_conditions'][k] == case[k] for k in ('position_offset_xy_m', 'yaw_offset_deg'))
    validate(report, items[:len(report)])
    for start in range(len(report), len(items), size):
        group = items[start:start + size]
        batch, _ = runner.evaluate_pole(checkpoint, group, device='cpu', output=output, custom_policy=identity)
        validate(batch, group)
        report.extend(batch)
        temp = partial.with_suffix('.tmp')
        temp.write_text(json.dumps(dict(key=key, rows=report)))
        temp.replace(partial)
        print(f'{len(report)}/{len(items)} saved', flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('group',choices=('dev','course','independent','fresh','new-starts'))
    p.add_argument('--first',type=int,default=0)
    p.add_argument('--count',type=int)
    p.add_argument('--batch-size',type=int,help='Save completed batches and resume the identical plan')
    args=p.parse_args()
    if args.batch_size is not None and args.batch_size<1:
        p.error('--batch-size must be positive')
    torch.set_num_threads(1)
    from functools import partial
    from pole_task import data
    # The upstream default writes to ~/.cache. Keep each evaluation self-contained.
    data.Q1Motions=partial(data.Q1Motions,cache_dir=args.output.parent/'cache')
    identity=load_custom_policy('student_posture:load',args.checkpoint,'cpu')
    rows=evaluation_plan(task='pole-weaving',episodes=40)
    if args.group!='course':
        seeds={'dev':[*range(72401,72409),*range(384005,384021)],'independent':range(504001,504025),
               'fresh':range(837401,837425),'new-starts':range(919501,919525)}[args.group]
        plan=[]
        for i,seed in enumerate(seeds):
            rng=np.random.default_rng(seed)
            angle=rng.uniform(0,2*np.pi);radius=.05*np.sqrt(rng.random())
            xy=(radius*np.array([np.cos(angle),np.sin(angle)])).tolist()
            plan.append(dict(rows[0],episode=i+1,seed=seed,position_offset_xy_m=xy,yaw_offset_deg=rng.uniform(-5,5)))
        rows=plan
    items=rows[args.first:args.first+args.count] if args.count else rows[args.first:]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    if args.batch_size:
        report=evaluate_batches(args.checkpoint,args.output,items,identity,args.batch_size)
    else:
        report,_=runner.evaluate_pole(args.checkpoint,items,device='cpu',output=args.output,custom_policy=identity)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    if args.group=='course' and len(report)==40:
        from course_evaluation.protocol import summarize,write_reports
        result=summarize(report,task='pole-weaving',mode='self_assessment',checkpoint=identity.identity)
        write_reports(result,args.output.with_name('evaluation.json'))
    assert len(report)==len(items) and all(r.get('status')!='invalid' for r in report),report[0]
    print(sum(row['success'] for row in report),'/',len(report))

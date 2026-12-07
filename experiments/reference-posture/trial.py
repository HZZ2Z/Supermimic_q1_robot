import argparse
from screen import DEV, OUT, atomic_json, bundle, measure, run_cases
from preview import PreviewController
from pole_task import COURSE_ROOT
from pole_task.source import source_robot_xml
import torch

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('case',choices=DEV)
    p.add_argument('--iterations',type=int,default=2)
    p.add_argument('--horizon',type=int,default=10)
    p.add_argument('--clearance',type=float,default=0.)
    p.add_argument('--track',action='store_true')
    p.add_argument('--knots',type=int,default=2)
    p.add_argument('--inverse',action='store_true')
    p.add_argument('--load-weight',type=float,default=0.)
    args = p.parse_args()
    torch.set_num_threads(1)
    d=OUT/(f'preview-h{args.horizon}-i{args.iterations}' + (f'-lift{args.clearance:g}' if args.clearance else '') + ('-track' if args.track else '') + (f'-k{args.knots}' if args.knots!=2 else '') + (f'-load{args.load_weight:g}' if args.load_weight else ''))
    if args.inverse:
        d=OUT/f'inverse-lift{args.clearance:g}'
    d.mkdir(exist_ok=True,parents=True)
    data=bundle(OUT)
    xml=source_robot_xml(COURSE_ROOT/'pole_task/source_manifest.json')
    if args.inverse:
        from inverse import InverseController
        policy=InverseController(data[0],xml,args.clearance)
    else:
        policy=PreviewController(data[0],xml,
                             iterations=args.iterations,horizon=args.horizon,clearance=args.clearance,track=args.track,knots=args.knots,load_weight=args.load_weight)
    try:
        rows=run_cases(policy,data,[args.case],d,record=True)
        atomic_json(d/f'{args.case}-row.json',rows[args.case])
        metric=measure(d,args.case)
        print(args.case,rows[args.case]['steps'],rows[args.case]['foot_slip_mean_m_s'],metric,flush=True)
    finally:
        policy.close()

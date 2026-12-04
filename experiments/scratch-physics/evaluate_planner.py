"""Evaluate a locked observation-only student/planner on development or final cases."""
import argparse
import json
from pathlib import Path
import numpy as np

from observation_planner import ObservationPlanner
from pole_task import COURSE_ROOT
from pole_task.source_playback import load_course_bundle
from pole_task.source_runtime import run_source_episode
from pole_task.source_training import atomic_json, digest, evaluation_cases_for, evaluation_score, source_acceptance


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student",type=Path,required=True);parser.add_argument("--preview",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True);parser.add_argument("--max-steps",type=int)
    parser.add_argument("--include-held-out",action="store_true")
    parser.add_argument("--fraction-weight",type=float,default=0.)
    args=parser.parse_args()
    if not 0 <= args.fraction_weight <= 1:
        parser.error("fraction-weight must be in [0,1]")
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((COURSE_ROOT/"pole_task/config-scratch-b.json").read_text())
    if not args.include_held_out: cfg["evaluation_case_ids"]=[]
    atomic_json(out/"config.json",cfg)
    robot,motions,by_name,_=load_course_bundle(out/"config.json",out/"ref",cache_dir=out/"cache")
    cases=evaluation_cases_for(cfg,list(by_name.values()))
    actor=ObservationPlanner(args.student,args.preview,fraction_weight=args.fraction_weight)
    rows={}
    protocol = {"fraction_weight":args.fraction_weight,"device":"cpu", "seed":20261103, "case_order":[c.case_id for c in cases],
                "max_steps":args.max_steps, "include_held_out":args.include_held_out,
                "student_sha256":actor.origin["checkpoint_sha256"], "preview_sha256":digest(args.preview),
                "policy_sha256":digest(Path(__file__).with_name("observation_planner.py")),
                "optimizer_sha256":digest(Path(__file__).with_name("make_labels.py"))}
    atomic_json(out/"protocol.json",protocol)
    try:
        for i,case in enumerate(cases):
            clip=list(by_name).index(case.case_id)
            episode=run_source_episode(actor,robot,motions,case,clip,out/"evaluation.xml",device="cpu",
                                       start_frame=0,seed=20261103+i,max_steps=args.max_steps)
            rows[case.case_id]=episode.result
            print(case.case_id,episode.steps,episode.result["root_xy_rmse_m"],
                  episode.result["foot_slip_mean_m_s"],episode.result["foot_slip_fraction"],flush=True)
            atomic_json(out/"progress.json",rows)
        accepted=source_acceptance(rows,cfg) and all(r["route_completed"] for r in rows.values())
        atomic_json(out/"result.json",{**protocol, "cases":rows,"passed":accepted,
                     "score":evaluation_score(rows,cfg) if accepted else None,
                     "source":"history_and_visible_goal_only","student_sha256":actor.origin["checkpoint_sha256"],
                     "median_decision_seconds":float(np.median(actor.times)),"mean_decision_seconds":float(np.mean(actor.times))})
    finally:
        actor.close()


if __name__=="__main__":
    main()

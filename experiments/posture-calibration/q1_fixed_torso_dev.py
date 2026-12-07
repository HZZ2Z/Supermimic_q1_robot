from pathlib import Path
import sys,json,torch
from pole_task.inference import load_pole_actor
from pole_task.source_playback import load_course_bundle
from pole_task.source_runtime import evaluate_source_cases
from pole_task.source_training import atomic_json
from gait import posture_measures,posture_rank,gait_metrics
from start_offset import evaluate_starts
p=Path(sys.argv[1]);out=p/'fixed-dev';out.mkdir(exist_ok=True)
parent=Path(sys.argv[2]);robot,m,cases,cfg=load_course_bundle(parent.parent/'config.json',out/'refs',cache_dir=out/'cache')
protocol=json.loads((p/'posture-protocol.json').read_text());rs=[]
for gain in map(float,sys.argv[3:]):
 actor,identity=load_pole_actor(parent,'cpu');actor.enable_torso_feedback(gain)
 cases_result=evaluate_source_cases(actor,robot,m,list(cases.values()),out/'dev.xml',seed=3102027,config=cfg,episode_metrics=gait_metrics)
 starts=evaluate_starts(actor,robot,m,cases['nominal-01'],out/'jitter.xml')
 rank=posture_rank(cases_result,starts,protocol['baseline'],protocol['guard'])
 rs.append(dict(gain=gain,cases=cases_result,starts=starts,rank=rank));atomic_json(out/'report.json',rs)
 print(gain,rank,posture_measures(cases_result),flush=True)

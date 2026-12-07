"""Save a development-qualified, physically calibrated control candidate for replay."""
from pathlib import Path
import sys,json,torch
from pole_task.inference import load_pole_actor
from pole_task.source_training import atomic_json,digest
from supermimic.checkpoint import atomic_save
root, parent, out = map(Path,sys.argv[1:4])
reports=[]
for name in (sys.argv[4:] or ['fixed-dev','recovery-dev']):
 p=root/name/'report.json'
 if p.exists():
  reports.extend((name,r) for r in json.loads(p.read_text()) if r['rank'][0])
origin,best=max(reports,key=lambda x:x[1]['rank'])
gains=list(map(float,str(best['gain']).split(',')))
gains=(gains+[0.]*5)[:5]
actor,idn=load_pole_actor(parent,'cpu')
actor.enable_torso_feedback(*gains)
data=torch.load(parent,map_location='cpu',weights_only=True)
cfg={**data['config'],'torso_feedback':gains}
identity={**data['identity'],'parent':str(parent.resolve()),'parent_sha256':digest(parent),'torso_feedback':gains,'posture_calibration':True,'calibration_report_sha256':digest(root/origin/'report.json')}
out.mkdir(parents=True,exist_ok=False)
atomic_json(out/'config.json',cfg);atomic_json(out/'identity.json',identity)
atomic_save(dict(actor=actor.state_dict(),format=data['format'],identity=identity,config=cfg,update=0),out/'best.pt')
x,ident=load_pole_actor(out/'best.pt','cpu')
assert all(torch.equal(v,x.state_dict()[k]) for k,v in actor.state_dict().items())
atomic_json(out/'selected.json',dict(origin=origin,gains=gains,rank=best['rank'],sha256=ident['checkpoint_sha256']))
print('calibrated baseline',origin,gains,best['rank'])

"""Freeze a development-qualified policy before running any holdout routes."""
import argparse
import json
import shutil
from pathlib import Path
import torch
from rank import score
from screen import DEV,OUT,PARENT_SHA,atomic_json,bundle,digest,measure,run_cases

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run')
    parser.add_argument('percent',type=int)
    parser.add_argument('destination')
    args=parser.parse_args()
    d=OUT/args.run
    src=d/f'{args.percent}-policy.pt'
    development=json.loads((d/f'dev-{args.percent}/rows.json').read_text())
    result=score(d/f'eval-{args.percent}')
    sha=digest(src)
    assert result['historical'] and result['form'] and len(development)==24
    assert all(r['success'] and r['checkpoint']['checkpoint_sha256']==sha for r in development)
    assert [r['seed'] for r in development]==[*range(72401,72409),*range(384005,384021)]
    dest=OUT/args.destination
    dest.mkdir(exist_ok=True)
    if (dest/'lock.json').exists():
        assert json.loads((dest/'lock.json').read_text())['sha256']==sha
    else:
        shutil.copy2(src,dest/'policy.pt')
        shutil.copy2(Path(__file__).with_name('student_posture.py'),dest/'student_posture.py')
        atomic_json(dest/'lock.json',dict(sha256=sha,parent_sha256=PARENT_SHA,dev=result,
                    development_starts=24,adapter_sha256=digest(dest/'student_posture.py'),
                    training_sources=json.loads((d/f'{args.percent}-sources.json').read_text()),
                    upstream_revision='2fe66a5867559ad4799e2fab62c4d0431354c37a'))
    assert digest(dest/'policy.pt')==sha
    torch.set_num_threads(1)
    actor=torch.jit.load(str(dest/'policy.pt')).eval()
    five=dest/'five'
    five.mkdir(exist_ok=True)
    rows=run_cases(actor,bundle(five),[*DEV,'eval-01'],five,record=True)
    atomic_json(five/'rows.json',rows)
    atomic_json(five/'metrics.json',{k:measure(five,k) for k in rows})
    print([(k,r['steps'],r['success']) for k,r in rows.items()])

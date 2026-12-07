"""Verify the frozen controller, paired results, official starts and 50 Hz videos."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

import imageio_ffmpeg as ff
import numpy as np

from rank import score
from screen import DEV,OUT,digest,atomic_json
from search import read

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('candidate',nargs='?',default='final')
    parser.add_argument('--policy-only',action='store_true')
    args=parser.parse_args()
    d=OUT/args.candidate
    lock=read(d/'lock.json')
    sha=digest(d/'policy.pt')
    assert sha==lock['sha256']
    assert digest(d/'student_posture.py')==lock['adapter_sha256']
    development=OUT/lock['dev']['name']
    result=score(development)
    assert result['historical'] and result['form']
    five=read(d/'five/rows.json')
    for k,steps in zip((*DEV,'eval-01'),[675,198,298,298,671]):
        row=five[k]
        assert row['steps']==steps and row['route_success'] and row['success']
        if k in DEV:
            with np.load(d/'five'/f'{k}.npz') as native,np.load(development/f'{k}.npz') as eager:
                np.testing.assert_array_equal(native['actions'],eager['actions'])
                np.testing.assert_array_equal(native['state'],eager['state'])
    groups={'course':range(20261103,20261143),'independent':range(504001,504025),'new-starts':range(919501,919525)}
    for group,seeds in groups.items():
        rows=read(d/group/'rows.json')
        assert [r['seed'] for r in rows]==list(seeds)
        assert all(r['success'] and r['checkpoint']['checkpoint_sha256']==sha and r.get('status')!='invalid' for r in rows)
    official=read(d/'course/evaluation.json')
    assert official['task_score_out_of_15']==15 and official['overall']['successes']==40
    videos={}
    for folder in (() if args.policy_only else ('side','replays')):
        for name,count in [('straight',199),('nominal-01',676)]:
            path=d/folder/f'{name}.mp4'
            frames,seconds=ff.count_frames_and_secs(str(path))
            assert frames==count and abs(seconds-count/50)<.03
            videos[str(path.relative_to(d))]=dict(frames=frames,seconds=seconds)
    with ZipFile(d/'q1_student_posture.zip','w',compression=ZIP_DEFLATED) as z:
        for name in ('student_posture.py','policy.pt'):
            z.write(d/name,name)
    with ZipFile(d/'q1_student_posture.zip') as z:
        assert hashlib.sha256(z.read('policy.pt')).hexdigest()==sha
        assert z.read('student_posture.py')==(d/'student_posture.py').read_bytes()
    dest='policy-verified.json' if args.policy_only else 'verified.json'
    atomic_json(d/dest,dict(sha256=sha,upstream_revision=lock['upstream_revision'],
                starts={k:len(v) for k,v in groups.items()},task_score=15.,routes={k:v['steps'] for k,v in five.items()},
                development=result,videos=videos,zip_sha256=digest(d/'q1_student_posture.zip')))
    print(f'Verified deployment files, all five trajectories, 88 locked starts and {len(videos)} videos.')
if __name__=='__main__':
    main()

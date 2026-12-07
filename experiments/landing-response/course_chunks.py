"""Course v3 with durable per-episode results; each input row is the registered plan."""
import argparse
from functools import lru_cache,partial

import torch
from course_evaluation import runner
from search import OUT,read,atomic_json,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('part',type=int,nargs='?');a=p.parse_args()
    torch.set_num_threads(1)
    dest=OUT/'course'
    plan=runner.evaluation_plan(task='pole-weaving',episodes=40)
    sha=read(OUT/'lock.json')['sha256']
    assert sha==digest(OUT/'candidate.pt')
    shards=dest/'episodes';shards.mkdir(exist_ok=True,parents=True)
    if a.part is not None:
        work=dest/f'worker-{a.part}'
        runner.load_course_bundle=lru_cache(maxsize=1)(partial(runner.load_course_bundle,cache_dir=work/'cache'))
        runner.load_pole_actor=lru_cache(maxsize=1)(runner.load_pole_actor)
        for index in range(a.part,len(plan),3):
            path=shards/f'{index:02}.json'
            if path.exists():
                prior=read(path)
                assert prior['seed']==plan[index]['seed'] and prior['checkpoint']['checkpoint_sha256']==sha and prior.get('status')!='invalid'
                continue
            rows,_=runner.evaluate_pole(OUT/'candidate.pt',[plan[index]],device='cpu',output=work/'evaluation.json')
            assert len(rows)==1 and rows[0].get('status')!='invalid',rows
            atomic_json(path,rows[0])
        return
    rows=[read(shards/f'{i:02}.json') for i in range(len(plan))]
    assert all(r['checkpoint']['checkpoint_sha256']==sha and r['seed']==x['seed'] and r['episode']==x['episode'] for r,x in zip(rows,plan))
    result=runner.summarize(rows,task='pole-weaving',mode='self_assessment',checkpoint=rows[0]['checkpoint'])
    result.update(upstream_revision=runner.UPSTREAM_REVISION,config=dict(episodes=40,device='cpu',duration_s=None,position_jitter_m=.05,yaw_jitter_deg=5.))
    files=runner.write_reports(result,dest/'evaluation.json')
    print(runner.format_console_report(result,*files))


if __name__=='__main__':main()

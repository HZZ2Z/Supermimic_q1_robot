"""Paired new starts for turns and S-weaving, in addition to official acceptance."""
from search import *
import argparse


def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('development','fresh'))
    p.add_argument('model',help='parent, locked, or development directory name')
    p.add_argument('route',choices=DEV)
    p.add_argument('--final-name')
    a=p.parse_args()
    root=OUT/'finalists'/a.final_name if a.final_name else OUT
    torch.set_num_threads(1)
    if a.model=='parent':
        actor,identity=load_pole_actor(PARENT,'cpu')
    elif a.model=='locked':
        assert digest(root/'candidate.pt')==read(root/'lock.json')['sha256']
        actor,identity=load_pole_actor(root/'candidate.pt','cpu')
    else:
        assert a.stage=='development'
        cfg=read(OUT/a.model/'screen.json')
        actor=configured(cfg['gain'],cfg.get('phase'),cfg.get('preview'),cfg.get('radius'),cfg.get('horizon'))
    d=root/f'{a.stage}-starts'/a.model/a.route
    d.mkdir(parents=True,exist_ok=True)
    data=bundle(d)
    seeds=range(851700,851708) if a.stage=='development' else range(975400,975424 if a.route=='nominal-01' else 975412)
    rows=evaluate_starts(actor,*data[:2],data[2][a.route],d/'offset.xml',seeds=seeds)
    atomic_json(d/'rows.json',rows)
    print(a.stage,a.model,a.route,sum(x['route_success'] for x in rows),len(rows),flush=True)


if __name__=='__main__':main()

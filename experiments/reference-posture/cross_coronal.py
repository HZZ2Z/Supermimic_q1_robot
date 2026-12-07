"""Cross two self-trained leg heads and two calibrated coronal controllers."""
import torch

from average import common_settings
from screen import OUT, atomic_json, digest
from supermimic.checkpoint import atomic_save


def main():
    d=OUT/'coronal-cross-r45';d.mkdir(exist_ok=True)
    paths=[OUT/'coronal-search-r42/100.pt',OUT/'pelvis-ppo-r41-3.2/750150.pt']
    left,right=[torch.load(p,weights_only=True) for p in paths]
    # These two experimental factors may differ; all other calibration must match.
    common_settings([dict(s,coronal_weights=torch.empty(0)) for s in (left,right)])
    assert left['parent']==right['parent'] and left['coronal_gain']==right['coronal_gain']==1.
    assert all(torch.equal(v,right['head'][k]) for k,v in left['head'].items() if k not in ('4.weight','4.bias'))
    origins={str(p.relative_to(OUT)):digest(p) for p in paths}
    for head in (0,50,100):
        for controller in (0,50,100):
            index=10000+head*1000+controller
            params={k:torch.lerp(v,right['head'][k],head/100) for k,v in left['head'].items()}
            w=torch.lerp(left['coronal_weights'],right['coronal_weights'],controller/100)
            if (head,controller) in ((0,0),(100,100)):
                continue
            atomic_save(dict(left,head=params,coronal_weights=w),d/f'{index}.pt')
            atomic_json(d/f'{index}-sources.json',dict(sources=origins,head_toward_r41=head/100,
                                                       controller_toward_r41=controller/100))


if __name__=='__main__':
    main()

"""Fit a shared landing predictor and validate it on separately seeded starts."""
import json

import numpy as np
import torch
from torch import nn

from contact_residual import touchdown_events
from fit_contact_head import policy_inputs
from landing_forecast import counts,features,sole_features
from pole_task.source_runtime import run_source_episode
from screen import DEV,OUT,atomic_json,bundle,digest
from start_offset import OffsetEnvironment,draw_offsets
from supermimic.checkpoint import atomic_save


def collect(d,policy,head,data):
    robot,motions,cases,_=data
    actor=torch.jit.load(str(policy),map_location='cpu').eval()
    support=torch.load(head,weights_only=True)['support_fit']
    datasets={}
    for n in range(14):
        group='train' if n<8 else ('calibration' if n<10 else 'test')
        for name in DEV:
            seed=887001+n
            path=d/f'{name}-{seed}.npz'
            if not path.exists():
                case=cases[name]
                assert case.split in ('train','retention')
                clip=next(i for i,c in enumerate(motions.cases) if c.identity==case.identity)
                xy,yaw=draw_offsets(np.random.default_rng(seed),1)
                xml=d/f'{name}.xml'
                env=OffsetEnvironment(case,xml,robot,seed=seed,offset_xy=xy[0],yaw_deg=yaw[0])
                episode=run_source_episode(actor,robot,motions,case,clip,xml,start_frame=0,seed=seed,environment=env)
                state=torch.from_numpy(episode.states[:-1])
                h,g=policy_inputs(data,case,state)
                _,observed=features(h,g,support)
                x=torch.cat((observed,sole_features(robot,h,g,state)),dim=-1).numpy()
                contacts=np.asarray(env._foot_contact_samples)
                assert len(contacts)==len(state)*env.decimation
                events=touchdown_events(contacts[...,0].astype(bool))
                mask=np.zeros(x.shape[:2],dtype=bool)
                for t,foot in events:
                    tick=t//env.decimation
                    mask[tick-4:tick,foot]=True
                keep=slice(5,-13)
                temp=path.with_suffix('.tmp.npz')
                np.savez_compressed(temp,x=x[keep].reshape(-1,x.shape[-1]),y=mask[keep].flatten(),
                                    completed=episode.result['route_success'],events=len(events))
                temp.replace(path)
            with np.load(path) as f:
                datasets.setdefault((group,name),[]).append((f['x'],f['y']))
        print('recorded',group,seed,flush=True)
    return datasets


def joined(data,group,name=None):
    chunks=[chunk for (g,k),items in data.items() if g==group and (k==name or name is None) for chunk in items]
    x,y=map(np.concatenate,zip(*chunks))
    return torch.from_numpy(x),torch.from_numpy(y).float()


def main():
    torch.set_num_threads(1)
    torch.manual_seed(173)
    d=OUT/'landing-starts-r73';d.mkdir(exist_ok=True)
    policy=OUT/'waist-validated-r65/policy.pt'
    head=OUT/'waist-response-r64/150.pt'
    from pathlib import Path
    import landing_forecast
    provenance=dict(policy=digest(policy),head=digest(head),script=digest(Path(__file__)),
                    features=digest(Path(landing_forecast.__file__)),first_seed=887001,
                    train_starts=8,calibration_starts=2,test_starts=4)
    src=d/'source.json'
    if src.exists():
        assert json.loads(src.read_text())==provenance
    else:
        atomic_json(src,provenance)
    data=collect(d,policy,head,bundle(d))
    x,y=joined(data,'train')
    mean=x.mean(0);scale=x.std(0).clamp_min(.02)
    def norm(x):
        return ((x-mean)/scale).clamp(-8,8)
    x=norm(x)
    model=nn.Sequential(nn.Linear(x.shape[1],24),nn.Tanh(),nn.Linear(24,1))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.002)
    for epoch in range(45):
        for ids in torch.randperm(len(x)).split(512):
            loss=nn.functional.binary_cross_entropy_with_logits(model(x[ids])[:,0],y[ids],pos_weight=y.new_tensor(4.))
            optimizer.zero_grad();loss.backward();optimizer.step()
    with torch.no_grad():
        def outputs(group,name=None):
            inputs,truth=joined(data,group,name)
            return model(norm(inputs))[:,0].sigmoid().numpy(),truth.bool().numpy()
        prob,truth=outputs('calibration')
        thresholds=np.linspace(.05,.99,95)
        calibration={float(t):counts(prob,truth,t) for t in thresholds}
        best=max(calibration,key=lambda t:2*calibration[t]['hits']/max(1,calibration[t]['actual']+calibration[t]['predicted']))
        precise=[t for t,c in calibration.items() if c['precision']>=.70 and c['hits']>0]
        cuts={'balanced':best}
        if precise:cuts['target_precision_70']=min(precise)
        results={key:{name:counts(*outputs('test',name),t) for name in DEV} for key,t in cuts.items()}
    atomic_save(dict(mean=mean,scale=scale,model=model.state_dict(),thresholds=cuts),d/'predictor.pt')
    atomic_json(d/'report.json',dict(source=provenance,thresholds=cuts,calibration={k:calibration[t] for k,t in cuts.items()},
                                     test=results,sha256=digest(d/'predictor.pt')))
    print(results,flush=True)


if __name__=='__main__':
    main()

"""Test whether public observations predict landing one to four control ticks ahead."""
import argparse
import json

import numpy as np
import torch
from scipy.special import expit

from fit_contact_head import policy_inputs
from screen import DEV, OUT, atomic_json, bundle, digest
from support_height import fit, support_features
from supermimic.robot import normalize_quat, quat_apply, quat_mul


def features(h,g,support):
    def legs(values):
        return values.reshape(-1,2,6)[:,:,[0,3,4]]
    current = legs(h[:,-1,:12])
    goals = g.reshape(-1,10,57)
    knee = current[:,:,1]
    bias = torch.ones_like(knee)
    ref = [legs(goals[:,step,7:19]) for step in (0,3,7)]
    ref_v = legs(goals[:,0,35:47])
    reference = torch.cat((bias[:,:,None],ref[0],ref[1]-ref[0],ref[2]-ref[1],ref_v),dim=-1)
    left = (support_features(h)@support).sigmoid()
    support_share = torch.stack((left,1-left),1)
    observed = torch.cat((reference,current-ref[0],legs(h[:,-1,22:34])*.1,
                          (knee-knee.flip(1))[:,:,None],support_share[:,:,None]),dim=-1)
    return reference,observed


def sole_features(robot,h,g,physical=None):
    frame=h[:,-1]
    up=-frame[:,47:50]
    tilt=normalize_quat(torch.stack((1+up[:,2],up[:,1],-up[:,0],torch.zeros_like(up[:,0])),1))
    pose=frame.new_zeros(len(h),57)
    pose[:,3:7]=tilt
    pose[:,7:29]=frame[:,:22]+robot.default_q
    pose[:,32:35]=quat_apply(tilt,frame[:,44:47])
    pose[:,35:57]=frame[:,22:44]

    def sole(state):
        points,velocity=robot.foot_kinematics(state)
        z=points[...,2]
        height=z.min(-1).values
        # Nearly level sole markers can exchange order under float32 rotations.
        weights=torch.softmax(-(z-height[:,:,None])/.001,dim=-1)
        vz=(weights*velocity[...,2]).sum(-1)
        return torch.stack((height-height.flip(1),vz-vz.flip(1),z.max(-1).values-height),-1)

    poses=[pose]
    for step in (0,3,7):
        ref=g.reshape(-1,10,57)[:,step].clone()
        ref[:,3:7]=quat_mul(tilt,ref[:,3:7])
        ref[:,7:29]+=robot.default_q
        ref[:,32:35]=quat_apply(tilt,3*ref[:,32:35])
        ref[:,35:57]*=10
        poses.append(ref)
    values=sole(torch.cat(poses)).chunk(4)
    # Removing the unobservable root translation and heading preserves these differences.
    if physical is not None:
        torch.testing.assert_close(values[0],sole(physical),atol=2e-5,rtol=1e-4)
    return torch.cat(values,-1)


def counts(probs,truth,threshold):
    active = probs>=threshold
    hits = np.count_nonzero(active & truth)
    return dict(precision=hits/max(1,active.sum()),recall=hits/max(1,truth.sum()),
                predicted=int(active.sum()),actual=int(truth.sum()),hits=int(hits))


def benchmark(groups,index):
    summary={}
    for name in DEV:
        train=[entry for key,entries in groups.items() if key!=name for entry in entries]
        x=np.concatenate([item[index] for item in train])
        y=np.concatenate([item[-1] for item in train])
        w=fit(x,y)
        prob=expit(x@w)
        def f1(t):
            m=counts(prob,y,t)
            return 2*m['hits']/max(1,m['predicted']+m['actual'])
        t=max(np.linspace(.05,.8,76),key=f1)
        tests=groups[name]
        truth=np.concatenate([item[-1] for item in tests])
        pred=expit(np.concatenate([item[index] for item in tests])@w)
        summary[name]=dict(threshold=t,positive_fraction=float(truth.mean()),**counts(pred,truth,t))
    return summary


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--sole',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    d=OUT/('landing-forecast-r72' if args.sole else 'landing-forecast-r71')
    d.mkdir(exist_ok=True)
    data=bundle(d)
    src=OUT/'waist-response-r66/100.pt'
    support=torch.load(src,weights_only=True)['support_fit']
    groups={name:[] for name in DEV}
    hashes={}
    for label,replays in (
            ('landing-phase-r69-labels',src.parent/'eval-100'),
            *((f'landing-phase-r69-{n}',OUT/f'landing-phase-r69-{n}/training-traces') for n in (855001,855011))):
        path=OUT/label/'events.json'
        events=json.loads(path.read_text())
        hashes[label]=digest(path)
        for name in DEV:
            case=data[2][name]
            assert case.split in ('train','retention')
            replay=replays/f'{name}.npz'
            assert digest(replay)==events[name]['replay_sha256']
            with np.load(replay) as f:
                state=torch.from_numpy(f['state'][:-1])
            h,g=policy_inputs(data,case,state)
            x1,x2=features(h,g,support)
            y=np.zeros((len(state),2),dtype=bool)
            for event in events[name]['events']:
                tick=event['substep']//10
                y[tick-4:tick,event['foot']]=True
            # The event finder censors both ends; score only fully observable windows.
            keep=slice(5,-13)
            candidates=[x1,x2]
            if args.sole:
                candidates.append(torch.cat((x2,sole_features(data[0],h,g,state)),dim=-1))
            groups[name].append((*[x[keep].flatten(0,1).numpy() for x in candidates],y[keep].flatten()))
    result=dict(parent_sha256=digest(src),events_sha256=hashes,reference=benchmark(groups,0),
                reference_and_observation=benchmark(groups,1))
    if args.sole:
        result['with_sole_geometry']=benchmark(groups,2)
    atomic_json(d/'route-holdout.json',result)
    for kind in ('reference','reference_and_observation',*(['with_sole_geometry'] if args.sole else [])):
        print(kind,{k:(round(v['precision'],3),round(v['recall'],3)) for k,v in result[kind].items()})


if __name__=='__main__':
    main()

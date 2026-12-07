"""Test whether small sagittal pulses can be selected using public pre-landing state."""
import json

import numpy as np
import torch

from fit_contact_head import policy_inputs
from screen import DEV,OUT,atomic_json,bundle,digest


def gather(data,directory):
    source=directory/'response.json'
    doc=json.loads(source.read_text())
    assert doc['amplitudes'][:5]==[0.,.015,-.015,.03,-.03]
    rows=[]
    for name in DEV:
        source=OUT/'waist-validated-r65/five' if doc.get('offset_seed') is None else directory
        file=source/f'{name}.npz'
        trial=doc['routes'][name]
        assert digest(file)==trial['source_sha']
        with np.load(file) as f:
            h,g=policy_inputs(data,data[2][name],torch.from_numpy(f['state'][:-1]))
        for event in trial['events']:
            foot=event['foot'];k=event['frame'];s=1-2*foot
            hip=6*foot;knee=hip+3
            frame=h[k,-1];preview=g[k].reshape(10,57)
            up=-frame[47:50]
            omega=3*(preview[:4,32:35]@up).mean().item()
            x=[1.,s*omega,abs(omega),frame[hip].item(),frame[knee].item(),
               .1*frame[22+hip].item(),.1*frame[22+knee].item(),
               frame[hip].item()-frame[6*(1-foot)].item(),preview[3,7+hip].item()-preview[0,7+hip].item()]
            def values(key):
                return np.array(event[key])[[0,3,4]]
            t,dist=values('time'),values('distance')
            if t[0]<=0:continue
            t_all,d_all=values('all_time'),values('all_distance')
            # Missing contact carries a cost and cannot earn an improvement.
            speed=np.divide(dist,t,out=np.full(3,dist[0]/t[0]+1.),where=t>0)
            objective=(speed-speed[0]+.25*(d_all/t_all-d_all[0]/t_all[0])
                       +.50*abs(t-t[0])/t[0]+2*values('root_delta_m'))
            rows.append(dict(name=name,origin=directory.name,x=x,objective=objective,dist=dist,time=t,
                             all_dist=d_all,all_time=t_all))
    return rows


def predict(train,test):
    x=np.array([r['x'] for r in train]);z=np.array([r['x'] for r in test])
    mean=x.mean(0);mean[0]=0.
    scale=x.std(0).clip(.02);scale[0]=1.
    x=(x-mean)/scale;z=(z-mean)/scale
    y=np.array([r['objective'] for r in train])
    ridge=len(x)*np.diag([.001]+[.10]*(x.shape[1]-1))
    coef=np.linalg.solve(x.T@x+ridge,x.T@y)
    return (z@coef).argmin(1)


def measure(rows,actions):
    def chosen(key):
        return np.array([row[key][i] for row,i in zip(rows,actions,strict=True)])
    dt=chosen('time');total=chosen('all_time')
    return dict(events=len(rows),applied=int(np.count_nonzero(actions)),missed_touchdown=int((dt<=0).sum()),
                slip_m_s=float(chosen('dist').sum()/dt.sum()),whole_window_m_s=float(chosen('all_dist').sum()/total.sum()),
                mean_penalized_cost=float(chosen('objective').mean()))


def main():
    torch.set_num_threads(1)
    d=OUT/'landing-response-r75';d.mkdir(exist_ok=True)
    data=bundle(d)
    origins=[OUT/'landing-pulse-r74',*[OUT/f'landing-pulse-r74-{n}' for n in (888501,888511,888521,888531)]]
    rows=[r for origin in origins for r in gather(data,origin)]
    report={}
    for field in ('origin','name'):
        groups=sorted({r[field] for r in rows})
        predictions={}
        for group in groups:
            train=[r for r in rows if r[field]!=group];test=[r for r in rows if r[field]==group]
            for r,a in zip(test,predict(train,test),strict=True):
                predictions[id(r)]=int(a)
        assert len(predictions)==len(rows)
        for name in DEV:
            test=[r for r in rows if r['name']==name]
            report.setdefault(field,{})[name]=dict(
                baseline=measure(test,[0]*len(test)),positive=measure(test,[1]*len(test)),
                negative=measure(test,[2]*len(test)),predicted=measure(test,[predictions[id(r)] for r in test]))
        print(field,[(k,round(v['baseline']['slip_m_s'],4),round(v['predicted']['slip_m_s'],4),
                       v['predicted']['applied'],v['predicted']['missed_touchdown']) for k,v in report[field].items()])
    atomic_json(d/'heldout.json',dict(origins={x.name:digest(x/'response.json') for x in origins},
                                     actions=[0.,.03,-.03],eligible_events=len(rows),results=report))


if __name__=='__main__':
    main()

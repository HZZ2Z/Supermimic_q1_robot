"""Prioritize heading corrections by their measured contact and tracking effects."""
import numpy as np
import torch
from scipy.stats import spearmanr

from axial_motion import measure as axial
from heading_contacts import features
from heading_probe import correct_heading
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,bundle,digest,measure,run_cases
from search import read
from supermimic.checkpoint import atomic_save
import mujoco as mj


def fit(groups):
    x,y=map(np.concatenate,zip(*groups))
    center=x.mean(0);scale=x.std(0).clip(.002)
    z=(x-center)/scale
    # A single large collision should not determine the gain at the other gait phases.
    trimmed=y.clip(np.quantile(y,.02,axis=0),np.quantile(y,.98,axis=0))
    bias=trimmed.mean(0)
    w=np.linalg.solve(z.T@z+len(z)*.06*np.eye(z.shape[1]),z.T@(trimmed-bias))
    matrix=w/scale[:,None]
    bias=bias-center@matrix
    pred=x@matrix+bias
    limits=np.maximum(np.quantile(pred,.90,axis=0),[.02,.02])
    return matrix,bias,limits


def pressure(pred,limits):
    # Retain more of a correction when its predicted heading benefit is large.
    normalized=(pred/limits).clip(0,1)
    return normalized[...,0]*(1-.5*normalized[...,1])


def demand(x):
    # For allocation .5 the unordered hip shares equal .5 ± .25 sqrt(1-4p(1-p)).
    asym=.25*np.sqrt((1-x[:,1]).clip(0,1))
    return np.minimum(.16,x[:,0]*(.5+asym))+np.minimum(.16,x[:,0]*(.5-asym))


class GatedHeading(torch.nn.Module):
    def __init__(self,actor,model,amount,fixed=None):
        super().__init__()
        self.actor=actor
        self.amount=amount;self.fixed=fixed
        for name,v in zip(('matrix','bias','limits'),model):
            self.register_buffer(name,torch.as_tensor(v,dtype=torch.float32))

    def reset(self,seed=None):
        self.actor.reset(seed)

    def forward(self,h,g):
        u=self.actor(h,g)
        if self.fixed is None:
            x=features(h,g,self.actor.support_fit)
            weight=1-self.amount*pressure(x@self.matrix+self.bias,self.limits)[:,None]
        else:
            weight=self.fixed
        full=correct_heading(h,g,u[:,:12],self.actor.support_fit,.5,0,self.actor.base.lower,self.actor.base.upper,.5)
        legs=u[:,:12]+weight*(full-u[:,:12])
        return torch.cat((legs,u[:,12:]),1)


def main():
    d=OUT/'contact-gate-r55';d.mkdir(exist_ok=True)
    groups={k:[] for k in DEV};origins={}
    for source in ['base','active','offset1','offset2']:
        base=OUT/('heading-contact-r55-'+source)
        manifest=read(base/'windows.json')
        origins[source]=digest(base/'windows.json')
        for k in DEV:
            path=base/f'{k}-windows.npz'
            assert digest(path)==manifest[k]['samples_sha256']
            with np.load(path) as samples:
                y=samples['outcomes']
                groups[k].append((samples['features'],np.column_stack((y[:,0]+y[:,3],y[:,1]))))
    def train(names):return fit([row for k in names for row in groups[k]])
    cv={}
    for k in DEV:
        model=train([name for name in DEV if name!=k]);w,b,limits=model
        x,y=map(np.concatenate,zip(*groups[k]))
        pred=x@w+b;gate=pressure(pred,limits);weight=(1-gate)
        matched=float(np.average(weight,weights=demand(x)))
        cv[k]=dict(windows=len(x),risk_rank_correlation=float(spearmanr(pred[:,0],y[:,0]).statistic),
                   yaw_rank_correlation=float(spearmanr(pred[:,1],y[:,1]).statistic),
                   retained=matched,
                   predicted_gate_outcomes=(weight[:,None]*y).mean(0).tolist(),
                   matched_constant_outcomes=(matched*y.mean(0)).tolist())
    w,b,limits=model=train(DEV)
    all_x=np.concatenate([x for v in groups.values() for x,_ in v])
    average=float(np.average(pressure(all_x@w+b,limits),weights=demand(all_x)))
    assert 0<=average<=1 and np.isfinite(w).all()
    atomic_save(dict(matrix=torch.tensor(w).float(),bias=torch.tensor(b).float(),limits=torch.tensor(limits).float()),d/'gate.pt')
    atomic_json(d/'fit.json',dict(sources=origins,gate_sha256=digest(d/'gate.pt'),mean_pressure=average,leave_one_route_out=cv))
    print('Mean suppression:',round(average,3),'held-out risk correlations:',[round(r['risk_rank_correlation'],3) for r in cv.values()],flush=True)
    torch.set_num_threads(1);data=bundle(d);actor=NaturalActor(data,True).eval()
    actor.load_head(torch.load(OUT/'coronal-cross-r45/10100.pt',weights_only=True))
    for amount in (.5,1.):
        for conditional in (False,True):
            label=f'{int(100*amount)}-'+('gated' if conditional else 'fixed')
            out=d/f'eval-{label}';out.mkdir(exist_ok=True)
            policy=GatedHeading(actor,model,amount,None if conditional else 1-amount*average).eval()
            rows=run_cases(policy,data,DEV,out,record=True)
            atomic_json(out/'rows.json',rows);atomic_json(out/'metrics.json',{k:measure(out,k) for k in DEV})
            metrics={}
            for k in DEV:
                scene=mj.MjModel.from_xml_path(str(out/f'{k}.xml'))
                with np.load(out/f'{k}.npz') as f:
                    metrics[k]=axial(scene,f['state'][:,:29],f['ref'][:len(f['state'])])
            atomic_json(out/'axial-motion.json',metrics)
            print(label,[(k,round(metrics[k]['pelvis_yaw']['gait_tracking_error_deg'],2),round(r['foot_slip_mean_m_s'],4)) for k,r in rows.items()],flush=True)


if __name__=='__main__':
    main()

"""Apply one small, timed hip/ankle pitch pulse using only public observations."""
import argparse
import json

import numpy as np
import torch
from torch import nn

from fit_contact_head import policy_inputs
from landing_forecast import features,sole_features
from screen import DEV,OUT,atomic_json,bundle,digest,measure,run_cases


class Detector(nn.Module):
    def __init__(self,robot,support,blob,support_only=False):
        super().__init__()
        self.robot=robot
        self.support_only=support_only
        self.register_buffer('support',support)
        self.register_buffer('center',blob['mean'])
        self.register_buffer('scale',blob['scale'])
        self.net=nn.Sequential(nn.Linear(len(self.center),24),nn.Tanh(),nn.Linear(24,1))
        self.net.load_state_dict(blob['model'])

    def forward(self,h,g):
        if self.support_only:
            from support_height import support_features
            left=(support_features(h)@self.support).sigmoid()
            share=torch.stack((left,1-left),dim=1)
            return torch.zeros_like(share),share
        _,observed=features(h,g,self.support)
        x=torch.cat((observed,sole_features(self.robot,h,g)),dim=-1)
        probability=self.net(((x-self.center)/self.scale).clamp(-8,8)).squeeze(-1).sigmoid()
        return probability,observed[:,:,-1]


class LandingPulse(nn.Module):
    def __init__(self,policy,detector,threshold,amplitude,lower,upper,max_support=1.,brake=None,observed_brake=None,continuous_swing=False):
        super().__init__()
        self.policy=policy
        self.detector=detector
        self.threshold=threshold
        self.amplitude=amplitude
        self.max_support=max_support
        self.continuous_swing=continuous_swing
        self.brake=brake
        self.observed_brake=observed_brake
        self.have_previous=False
        self.register_buffer('previous_goal',torch.zeros(1,570))
        self.register_buffer('previous_direction',torch.zeros(1,2,3))
        self.register_buffer('active',torch.zeros(1,2,dtype=torch.bool))
        self.register_buffer('allowed',torch.zeros(1,2,dtype=torch.bool))
        self.register_buffer('age',torch.full((1,2),10,dtype=torch.long))
        self.register_buffer('envelope',torch.tensor([.5,1.,1.,.5,0.]))
        self.register_buffer('lower',lower)
        self.register_buffer('upper',upper)

    @torch.jit.export
    def reset(self,seed:int=0):
        self.policy.reset(seed)
        self.active.zero_()
        self.allowed.zero_()
        self.previous_direction.zero_()
        self.previous_goal.zero_()
        self.have_previous=False
        self.age.fill_(10)

    def forward(self,h:torch.Tensor,g:torch.Tensor)->torch.Tensor:
        a=self.policy(h,g)
        probability,support=self.detector(h,g)
        active=probability>=self.threshold
        trigger=active & ~self.active & (self.age>=10)
        age=torch.where(trigger,torch.zeros_like(self.age),self.age)
        self.allowed.copy_(torch.where(trigger,support<=self.max_support,self.allowed))
        amount=self.amplitude*self.envelope[age.clamp(0,4)]*self.allowed
        if self.continuous_swing:
            amount=self.amplitude*(support<=self.max_support).to(support)
        self.age.copy_((age+1).clamp(max=10))
        self.active.copy_(active)
        if self.observed_brake is not None:
            if self.have_previous and bool(torch.any(amount!=0)):
                ids=[0,3,4,6,9,10]
                change=(amount[:,:,None]*self.observed_brake(h,g,self.previous_goal)).flatten(1)
                a[:,ids]=(a[:,ids]+change).clamp(self.lower[ids],self.upper[ids])
            self.previous_goal.copy_(g)
            self.have_previous=True
        elif self.brake is None:
            for side in range(2):
                hip=6*side
                a[:,hip]=(a[:,hip]+amount[:,side]).clamp(self.lower[hip],self.upper[hip])
                a[:,hip+4]=(a[:,hip+4]-amount[:,side]).clamp(self.lower[hip+4],self.upper[hip+4])
        else:
            ids=[0,3,4,6,9,10]
            change=(amount[:,:,None]*self.previous_direction).flatten(1)
            a[:,ids]=(a[:,ids]+change).clamp(self.lower[ids],self.upper[ids])
            # The first reference frame in this tick's public preview is next tick's target.
            self.previous_direction.copy_(self.brake(h,g))
        return a


@torch.no_grad()
def main():
    from refine import NaturalActor
    parser=argparse.ArgumentParser()
    parser.add_argument('--r70',action='store_true',help='Cross the selected waist feedback with the negative pitch pulse')
    parser.add_argument('--support-gate',action='store_true',help='At a trigger, suppress the pulse if this foot still bears appreciable load')
    parser.add_argument('--reference-brake',action='store_true',help='Compare reference-driven three-joint corrections with R78')
    parser.add_argument('--observed-brake',action='store_true',help='Drive the same three joints from measured foot motion')
    parser.add_argument('--relative-clearance',action='store_true',help='Correct the swing sole height relative to the opposite reference foot')
    parser.add_argument('--continuous-swing',action='store_true',help='Allow the same clearance correction throughout unloaded swing')
    parser.add_argument('--clearance-parent',action='store_true',help='Apply the fixed R76 late pulse on top of the continuous R89 clearance policy')
    args=parser.parse_args()
    if args.support_gate and not args.r70:
        parser.error('The support-gate comparison uses the R77 waist and pulse settings')
    if args.reference_brake and not args.support_gate:
        parser.error('The reference brake comparison uses the calibrated R78 support gate')
    if args.observed_brake and not args.reference_brake:
        parser.error('The observed variant uses the reference brake comparison')
    if args.relative_clearance and (not args.reference_brake or args.observed_brake):
        parser.error('Relative clearance uses the reference pose')
    if args.continuous_swing and not args.relative_clearance:
        parser.error('The swing-duration comparison uses the R88 relative-clearance correction')
    if args.clearance_parent and (not args.r70 or args.support_gate):
        parser.error('The late pulse comparison uses the R89 parent and original R76 trigger')
    torch.set_num_threads(1)
    run='waist-landing-r77' if args.r70 else 'landing-stream-r76'
    if args.support_gate:run='landing-support-r78'
    if args.reference_brake:run='reference-stream-r81'
    if args.observed_brake:run='observed-stream-r84'
    if args.relative_clearance:run='clearance-stream-r88'
    if args.continuous_swing:run='swing-clearance-r89'
    if args.clearance_parent:run='late-landing-r92'
    d=OUT/run;d.mkdir(exist_ok=True)
    data=bundle(d)
    raw=OUT/'waist-response-r64/150.pt'
    src=OUT/('waist-confirm-r70/100-policy.pt' if args.r70 else 'waist-validated-r65/policy.pt')
    reference=OUT/('waist-confirm-r70/eval-100' if args.r70 else 'waist-validated-r65/five')
    if args.clearance_parent:
        src=OUT/'swing-clearance-r89/25-policy.pt'
        reference=src.parent/'eval-25'
    parent=torch.load(raw,weights_only=True)
    bounds=NaturalActor(data,True).eval().base
    fore=OUT/'landing-starts-r73'
    blob=torch.load(fore/'predictor.pt',weights_only=True)
    setting=json.loads((fore/'triggers.json').read_text())
    assert setting['predictor_sha']==digest(fore/'predictor.pt')
    max_support=1.
    if args.support_gate:
        gate=json.loads((OUT/'landing-support-r78/gate.json').read_text())
        assert gate['predictor_sha']==setting['predictor_sha'] and gate['probability']==setting['threshold']
        max_support=gate['max_support']
    detector=Detector(data[0],parent['support_fit'],blob,args.continuous_swing).eval()
    with np.load(OUT/'waist-validated-r65/five/straight.npz') as f:
        h,g=policy_inputs(data,data[2]['straight'],torch.from_numpy(f['state'][:-1]))
    traced=torch.jit.trace(detector,(h[:1],g[:1]),check_trace=False).eval()
    for i in [0,1,19,70,100,150]:
        torch.testing.assert_close(traced(h[i:i+1],g[i:i+1]),detector(h[i:i+1],g[i:i+1]),atol=2e-5,rtol=1e-4)
    choices=[(0,0.),(2,-.015)] if args.r70 else [(0,0.),(1,.015),(2,-.015)]
    brake=observed=None
    if args.reference_brake:
        from public_brake import ReferenceBrake,verify_geometry
        eager=ReferenceBrake(data[0],args.relative_clearance).eval()
        atomic_json(d/'geometry-check.json',verify_geometry(eager,data))
        brake=torch.jit.trace(eager,(h[:1],g[:1]),check_trace=False).eval()
        for i in (3,27,58,121):
            torch.testing.assert_close(brake(h[i:i+1],g[i:i+1]),eager(h[i:i+1],g[i:i+1]),atol=1e-6,rtol=1e-5)
        choices=[(0,0.),(25,.25)] if args.relative_clearance else [(0,0.),(25,.25),(50,.5)]
    if args.observed_brake:
        from public_brake import ObservedBrake
        estimator=ObservedBrake(data[0]).eval()
        observed=torch.jit.trace(estimator,(h[1:2],g[1:2],g[:1]),check_trace=False).eval()
        for i in (3,27,58,121):
            example=h[i:i+1],g[i:i+1],g[i-1:i]
            torch.testing.assert_close(observed(*example),estimator(*example),atol=1e-6,rtol=1e-5)
        brake=None
        choices=[(0,0.),(50,.5)]
    for ix,amp in choices:
        policy=LandingPulse(torch.jit.load(str(src)),traced,setting['threshold'],amp,bounds.lower,bounds.upper,max_support,brake,observed,args.continuous_swing).eval()
        saved=torch.jit.script(policy)
        tmp=d/f'{ix}.tmp'
        saved.save(str(tmp))
        saved=torch.jit.load(str(tmp)).eval()
        saved.reset(8);policy.reset(8)
        for i in range(40):
            torch.testing.assert_close(saved(h[i:i+1],g[i:i+1]),policy(h[i:i+1],g[i:i+1]),atol=1e-6,rtol=0)
        dest=d/f'{ix}-policy.pt';tmp.replace(dest)
        out=d/f'eval-{ix}';out.mkdir(exist_ok=True)
        rows=run_cases(saved,data,DEV,out,record=True)
        if not amp:
            for k in DEV:
                with np.load(out/f'{k}.npz') as a,np.load(reference/f'{k}.npz') as b:
                    np.testing.assert_array_equal(a['state'],b['state'])
        atomic_json(out/'rows.json',rows)
        atomic_json(out/'metrics.json',{k:measure(out,k) for k in DEV})
        atomic_json(d/f'{ix}-sources.json',dict(policy_sha=digest(dest),parent_sha=digest(src),predictor_sha=setting['predictor_sha'],
                    threshold=setting['threshold'],signed_amplitude=amp,max_support_at_trigger=max_support,
                    reference_velocity_correction=args.reference_brake and not args.observed_brake and not args.relative_clearance,
                    relative_swing_clearance=args.relative_clearance,
                    throughout_unloaded_swing=args.continuous_swing,
                    observed_velocity_correction=args.observed_brake))
        print(ix,amp,[(k,v['steps'],round(v['foot_slip_phases']['touchdown']['slip_mean_m_s'],4)) for k,v in rows.items()],flush=True)


if __name__=='__main__':
    main()

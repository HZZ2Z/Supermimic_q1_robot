"""On-policy balance adaptation after restoring the physical shoulder and elbow ranges."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from screen import ROOT, OUT, DEV, PARENT, PARENT_SHA, atomic_json, bundle, digest, measure, run_cases
from distill import init
from pole_task import COURSE_ROOT
from pole_task.source_playback import load_course_bundle
from pole_task.physics_student import angle_delta, observed_torso_roll, target_torso_roll, torso_roll_feedback
from ppo import ParallelCourse, loaded_slip
from supermimic.checkpoint import atomic_save


class NaturalActor(nn.Module):
    def __init__(self,data,tracking=False):
        super().__init__()
        self.base=init(data,1.)
        self.tracking=tracking
        self.mix=.55
        self.waist_gain=0.
        self.waist_window=1
        self.waist_rate=.026
        self.register_buffer("waist_ff",torch.empty(0))
        self.register_buffer("waist_response_weights",torch.empty(0))
        self.waist_response_gain=0.
        self.register_buffer("support_fit",torch.empty(0))
        self.register_buffer("support_gains",torch.empty(0))
        self.register_buffer("coronal_weights",torch.empty(0))
        self.coronal_gain=0.
        self.heading_gain=0.
        self.heading_shift=0
        self.heading_allocation=1.
        self.heading_risk_gain=0.
        self.placement_gain=0.
        self.base.requires_grad_(False)
        assert not self.base.actor.goal_velocity
        self.head=nn.Sequential(nn.Linear(self.base.actor.network[0].in_features+12,192),nn.SiLU(),nn.Linear(192,128),nn.SiLU(),nn.Linear(128,12))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def load_head(self, checkpoint):
        self.head.load_state_dict(checkpoint['head'])
        self.waist_gain=float(checkpoint.get('waist_gain',0.))
        self.waist_rate=float(checkpoint.get('waist_rate',.026))
        if not np.isfinite(self.waist_rate) or self.waist_rate<0:
            raise ValueError('Invalid waist rate feedback')
        self.waist_ff=checkpoint.get('waist_ff',torch.empty(0)).to(self.waist_ff)
        if self.waist_ff.shape not in ((0,), (43,)) or not self.waist_ff.isfinite().all():
            raise ValueError('Invalid reference-based waist correction')
        self.waist_response_weights=checkpoint.get('waist_response_weights',torch.empty(0)).to(self.waist_ff)
        self.waist_response_gain=float(checkpoint.get('waist_response_gain',0.))
        if (self.waist_response_weights.shape not in ((0,),(9,)) or not self.waist_response_weights.isfinite().all()
                or not np.isfinite(self.waist_response_gain) or (self.waist_response_gain and not self.waist_response_weights.numel())):
            raise ValueError('Invalid impulse-response waist feedback')
        self.support_fit=checkpoint.get("support_fit",torch.empty(0)).to(self.support_fit)
        self.support_gains=checkpoint.get("support_gains",torch.empty(0)).to(self.support_gains)
        if (self.support_fit.numel(),self.support_gains.numel()) not in ((0,0),(26,6)):
            raise ValueError("Incompatible support calibration")
        if not self.support_fit.isfinite().all() or not self.support_gains.isfinite().all():
            raise ValueError("Nonfinite support calibration")
        self.coronal_weights=checkpoint.get('coronal_weights',torch.empty(0)).to(self.support_fit)
        self.coronal_gain=float(checkpoint.get('coronal_gain',0.))
        if (not np.isfinite(self.coronal_gain) or self.coronal_gain<0 or
                self.coronal_weights.shape not in ((0,),(11,2)) or not self.coronal_weights.isfinite().all() or
                (self.coronal_gain and (not self.coronal_weights.numel() or not self.support_fit.numel()))):
            raise ValueError('Invalid coronal feedback calibration')
        self.heading_gain=float(checkpoint.get('heading_gain',0.))
        self.heading_shift=checkpoint.get('heading_shift',0)
        self.heading_allocation=float(checkpoint.get('heading_allocation',1.))
        self.heading_risk_gain=float(checkpoint.get('heading_risk_gain',0.))
        self.placement_gain=float(checkpoint.get('placement_gain',0.))
        if not np.isfinite(self.placement_gain) or (self.placement_gain and not self.support_fit.numel()):
            raise ValueError('Invalid swing-foot placement calibration')
        if (not np.isfinite(self.heading_gain) or self.heading_shift not in range(-3,2)
                or not 0<=self.heading_allocation<=2
                or not np.isfinite(self.heading_risk_gain)
                or ((self.heading_gain or self.heading_risk_gain) and not self.support_fit.numel())):
            raise ValueError('Invalid heading feedback calibration')
        self.waist_window=int(checkpoint.get('waist_window',1))
        if not 1<=self.waist_window<=10:
            raise ValueError('Waist averaging window must fit the public observation history')
        if not np.isfinite(self.waist_gain):
            raise ValueError('Nonfinite waist feedback gain')

    def reset(self,seed=None):
        self.base.reset(seed)

    def inputs(self,h,g):
        actor=self.base.actor
        f=(actor.features(h,g)-actor.feature_center)/actor.feature_scale
        f=f.clamp(-8,8)
        previous=h[:,-1,50:62]
        return torch.cat((f,previous),dim=1)

    def waist_error(self,h,g):
        if self.waist_window==1:
            return torso_roll_feedback(h,g)
        w=self.waist_window
        up=-h[:,-1,47:50]
        target=target_torso_roll(up,g)
        rate=angle_delta(target_torso_roll(up,g[:,57:114]),target)
        # Align recent observed rolls to the same reference phase before averaging.
        offsets=torch.arange(1-w,1,device=h.device,dtype=h.dtype)
        actual=observed_torso_roll(h[:,-w:].reshape(-1,78)).reshape(-1,w)
        return angle_delta(target[:,None]+rate[:,None]*offsets,actual).mean(1)

    def prior(self,h,g):
        u=self.base.prior(h,g)
        if self.tracking:
            # Invert the Q1 roll-then-yaw waist kinematics against observed gravity.
            up=-h[:,-1,47:50]
            x,y,z=up.unbind(-1)
            yaw=g[:,20]
            desired=target_torso_roll(up,g).tan()
            mag=torch.sqrt(yaw.cos().square()+desired.square()).clamp_min(.05)
            denom=torch.sqrt(y.square()+z.square()).clamp_min(.05)*mag
            waist=torch.atan2(desired,yaw.cos())+(x*yaw.sin()/denom).clamp(-1,1).asin()-torch.atan2(y,z)
            rate=h[:,-1,44]-3*g[:,32]
            if self.waist_gain:
                waist=waist+self.waist_gain*self.waist_error(h,g)
            if self.waist_ff.numel():
                from waist_feedforward import features
                joints=g.reshape(-1,10,57)[:,[0,4,8],7:21]
                correction=features(joints)@self.waist_ff[1:]+self.waist_ff[0]
                waist=waist+correction.clamp(-.10,.10)
            u[:,12]=(2*(waist-self.waist_rate*rate)).clamp(self.base.lower[12],self.base.upper[12])
            if self.waist_response_gain:
                from waist_response import inputs as waist_inputs
                correction=(self.waist_response_gain*(waist_inputs(h,g)@self.waist_response_weights)).clamp(-.045,.045)
                u[:,12]=(u[:,12]+correction).clamp(self.base.lower[12],self.base.upper[12])
            ref=(2*g[:,7:19]+.36*g[:,35:47]).clamp(self.base.lower[:12],self.base.upper[:12])
            u[:,:12]=torch.lerp(u[:,:12],ref,self.mix)
        return u

    def leg_action(self,h,g,base,correction):
        legs=(base[:,:12]+correction).clamp(self.base.lower[:12],self.base.upper[:12])
        if self.support_fit.numel():
            from support_height import correct_support_pose
            legs=correct_support_pose(h,g,legs,self.support_fit,self.support_gains,self.base.lower,self.base.upper)
        if self.coronal_gain:
            from coronal import correct
            legs=correct(h,g,legs,self.support_fit,self.coronal_weights,self.coronal_gain,self.base.lower,self.base.upper)
        if self.heading_gain or self.heading_risk_gain:
            from heading_probe import correct_heading
            gain=self.heading_gain
            if self.heading_risk_gain:
                from right_recovery import route_risk
                gain=gain+self.heading_risk_gain*route_risk(h,g)
            legs=correct_heading(h,g,legs,self.support_fit,gain,self.heading_shift,
                                 self.base.lower,self.base.upper,self.heading_allocation)
        if self.placement_gain:
            from right_recovery import lateral_placement
            legs=lateral_placement(h,g,legs,self.support_fit,self.placement_gain,self.base.lower,self.base.upper)
        return legs

    def settings(self):
        return dict(waist_gain=self.waist_gain,waist_window=self.waist_window,
                    waist_ff=self.waist_ff.detach().cpu(),waist_rate=self.waist_rate,
                    waist_response_weights=self.waist_response_weights.detach().cpu(),waist_response_gain=self.waist_response_gain,
                    support_fit=self.support_fit.detach().cpu(),support_gains=self.support_gains.detach().cpu(),
                    coronal_weights=self.coronal_weights.detach().cpu(),coronal_gain=self.coronal_gain,
                    heading_gain=self.heading_gain,heading_shift=self.heading_shift,heading_allocation=self.heading_allocation,
                    heading_risk_gain=self.heading_risk_gain,placement_gain=self.placement_gain)

    def forward(self,h,g):
        f=self.inputs(h,g)
        u=self.prior(h,g)
        u[:,:12]=self.leg_action(h,g,u,self.head(f))
        return u


class ContactRollouts:
    def __init__(self, worker, dt, reload_tracker=None, solver_contacts=False, solver_speed=False, approach=None):
        self.worker=worker
        self.dt=dt
        self.reload_tracker=reload_tracker
        self.solver_contacts=solver_contacts
        self.solver_speed=solver_speed
        self.approach=approach

    def rollout(self,*args,**kwargs):
        state,sensors=self.worker.rollout(*args,**kwargs)
        if self.solver_contacts:
            from foot_wrenches import measured
            loaded,speed,load=measured(sensors,with_load=True)
            final_load=load[:,-1]*loaded[:,-1]
            self.support_share=final_load/final_load.sum(-1,keepdims=True).clip(1)
        if self.approach is not None:
            self.approach_cost=self.approach.measure(sensors,loaded)
        if self.solver_speed:
            self.speed=(loaded*speed).sum((1,2))/loaded.sum((1,2)).clip(1)
        else:
            self.speed,_=loaded_slip(sensors,self.dt)
        if self.reload_tracker is not None:
            if self.solver_contacts:
                self.reload_speed=self.reload_tracker.contribution(loaded,speed)
            else:
                self.reload_speed=self.reload_tracker.measure(sensors)
        return state,sensors

    def close(self):
        self.worker.close()


def train(directory, updates, tracking, continuation=None, recovery=False, impact=False, slip_speed_weight=3.5, reload_weight=0., solver_contacts=False, solver_speed=False, touchdown_weight=0., actor_lr=None, seed=512052, pose_weight=16., anchor_weight=0., landing_weight=0., landing_time="approach", hf_weight=0., landing_starts=0., start_height_weight=0., support_pose_weight=0., last_layer_only=False, roll_weight=None, leg_rows='all', turn_bank=None, turn_group='hard', turn_share=.5):
    torch.manual_seed(seed);np.random.seed(seed)
    cfg=__import__('json').loads((COURSE_ROOT/'pole_task/config-scratch-b.json').read_text())
    cfg['evaluation_case_ids']=[]
    atomic_json(directory/'train-config.json',cfg)
    data=load_course_bundle(directory/'train-config.json',directory/'refs',cache_dir=directory/'cache')
    assert set(data[2])==set(DEV) and digest(PARENT)==PARENT_SHA
    if roll_weight is None:
        roll_weight=.8 if impact else 1.35 if recovery else .24
    sim=ParallelCourse(*data[:3],directory,48,6,'cpu',nominal_share=.25 if recovery else .40,slip_fraction_weight=.65,
                       fall_penalty=16. if recovery else 10.,force_slip=True,position_weight=1.5,roll_weight=roll_weight,
                       pelvis_rate_weight=.32 if recovery else 0.,
                       torso_weight=.5)
    turn_restarts=None
    if turn_bank is not None:
        from right_recovery import RightTurnRestarts
        turn_restarts=RightTurnRestarts(turn_bank,turn_group,seed+13)
    approach=None
    if impact:
        from reload_slip import ReloadSlip
        tracker=ReloadSlip(sim.count,sim.dt) if (reload_weight or touchdown_weight) else None
        from approach_cost import ApproachCost
        approach=ApproachCost(sim.count,sim.dt) if (landing_weight or landing_starts) else None
        if solver_contacts:
            from mujoco import MjData
            from foot_wrenches import instrument
            sim.models=[instrument(directory,c.case_id,m,positions=approach is not None) for c,m in zip(sim.cases,sim.models)]
            sim.buffers=[MjData(sim.models[0]) for _ in sim.buffers]
        sim.workers=ContactRollouts(sim.workers,sim.dt,tracker,solver_contacts,solver_speed,approach)
    pol=NaturalActor(data,tracking)
    if tracking:
        checkpoint=continuation or OUT/'ppo/500.pt'
        initial=torch.load(checkpoint,weights_only=True)
        assert initial['parent']==PARENT_SHA
        pol.load_head(initial)
    if last_layer_only:
        pol.head[:-1].requires_grad_(False)
    if leg_rows!='all':
        last=pol.head[-1]
        trainable={'coronal':[1,5,7,11],'yaw':[2,8]}[leg_rows]
        row_mask=last.bias.new_zeros(12)
        row_mask[trainable]=1.
        last.weight.register_hook(lambda grad: grad*row_mask[:,None])
        last.bias.register_hook(lambda grad: grad*row_mask)
    anchor=deepcopy(pol.head).eval().requires_grad_(False) if anchor_weight else None
    actor_lr=actor_lr if actor_lr is not None else (.000085 if continuation else .00013)
    atomic_json(directory/'lineage.json', dict(parent=PARENT_SHA, training_cases=list(data[2]), updates=updates,
                seed=seed, actor_lr=actor_lr, turn_bank_sha256=digest(turn_bank) if turn_bank else None, turn_group=turn_group if turn_bank else None, turn_share=turn_share if turn_bank else 0., roll_weight=roll_weight, pose_weight=pose_weight, anchor_weight=anchor_weight, landing_weight=landing_weight, landing_time=landing_time, hf_weight=hf_weight, landing_starts=landing_starts, start_height_weight=start_height_weight, support_pose_weight=support_pose_weight, last_layer_only=last_layer_only, leg_rows=leg_rows, tracking=tracking, recovery=recovery, impact=impact,
                slip_speed_weight=slip_speed_weight if impact else 0., reload_weight=reload_weight, solver_contacts=solver_contacts, solver_speed=solver_speed, touchdown_weight=touchdown_weight, initial_head=digest(checkpoint) if tracking else None,
                continue_from=str(continuation) if continuation else None))
    opt=torch.optim.Adam([q for q in pol.head.parameters() if q.requires_grad],lr=actor_lr)
    val=nn.Sequential(nn.Linear(pol.head[0].in_features,192),nn.SiLU(),nn.Linear(192,128),nn.SiLU(),nn.Linear(128,1))
    vo=torch.optim.Adam(val.parameters(),lr=.0006)
    sim.reset(np.ones(sim.count,dtype=bool))
    hf=None
    if hf_weight:
        import sys
        sys.path.insert(0,str(ROOT/'experiments/torso-jitter'))
        from highfreq import RatePenalty
        hf=RatePenalty(sim.cases,sim.count)
        hf.reset(np.arange(sim.count),sim.state[:,1:30],sim.clip,sim.frame)
    from collections import deque
    preceding=deque(maxlen=17)
    bank=None
    if landing_starts:
        from landing_starts import LandingStarts
        bank=LandingStarts(sim.cases,seed+1)
    try:
        for update in range(1,updates+1):
            sim.start_offset_scale=min(1.,update/60)
            pol.mix=.55 if continuation else .55*min(1.,update/200)
            if continuation:
                sim.start_offset_scale=1.
                sim.slip_fraction_weight=.65+min(1.,update/250)*1.15
            xs=[];ys=[];logs=[];vals=[];rewards=[];masks=[]
            with torch.no_grad():
                for _ in range(32):
                    _,g,target,_=sim.inputs()
                    h=sim.history
                    f=pol.inputs(h,g)
                    base=pol.prior(h,g)
                    dist=Normal(pol.head(f),.12)
                    a=dist.sample()
                    cmd=base.clone()
                    cmd[:,:12]=pol.leg_action(h,g,base,a)
                    xs.append(f);ys.append(a);logs.append(dist.log_prob(a).sum(-1));vals.append(val(f).flatten())
                    if recovery:
                        preceding.append((sim.state.copy(),sim.clip.copy(),sim.frame.copy(),sim.previous.clone(),sim.history.clone()))
                    reward,done=sim.step(cmd)
                    if hf is not None:
                        cost=hf.update(sim.state[:,1:30],sim.clip,sim.frame)
                        reward-=hf_weight*torch.as_tensor(cost,dtype=reward.dtype)*(~done)
                    if impact:
                        reward-=slip_speed_weight*torch.as_tensor(sim.workers.speed,dtype=reward.dtype).clamp_max(1.6)
                    if reload_weight:
                        reward-=reload_weight*torch.as_tensor(sim.workers.reload_speed,dtype=reward.dtype)
                    if touchdown_weight:
                        reward-=touchdown_weight*torch.as_tensor(tracker.touchdown_speed,dtype=reward.dtype)
                    if landing_weight:
                        cost=sim.workers.approach_cost if landing_time=="approach" else approach.impact_cost
                        reward-=landing_weight*torch.as_tensor(cost,dtype=reward.dtype)
                    if approach is not None:
                        approach.reset(done.numpy())
                    if reload_weight or touchdown_weight:
                        tracker.reset(done.numpy())
                    state=sim.inputs()[0]
                    if start_height_weight:
                        early=torch.from_numpy(sim.frame<=25) & ~done
                        dz=state[:,2]-target[:,2]
                        reward+=start_height_weight*torch.expm1(-dz.square()/.02**2)*early
                    joint_error=(state[:,7:19]-target[:,7:19]).square()
                    if support_pose_weight:
                        early=torch.from_numpy(sim.frame<=25) & ~done
                        load=torch.as_tensor(sim.workers.support_share,dtype=reward.dtype)
                        # These joints accounted for the largest configuration errors in nominal startup.
                        proximal=joint_error.reshape(-1,2,6)[:,:,[0,1,2,4,5]].mean(-1)
                        cost=(load*proximal).sum(-1)
                        reward+=support_pose_weight*torch.expm1(-cost/.10**2)*early
                    pose=joint_error.mean(-1)
                    reward+=1.5*torch.exp(-pose/.13**2)*(~done)
                    if tracking:
                        reward-=pose_weight*pose.clamp_max(.18)*(~done)
                    if bank is not None:
                        bank.observe(preceding,approach.events)
                    if bank is not None or turn_restarts is not None:
                        fresh=done.numpy().copy()
                    if recovery and len(preceding)==preceding.maxlen:
                        prev,clip,frame,action,oldh=preceding[0]
                        _,ci,t,_,_=preceding[-1]
                        # Revisit an actual approach to a failed turn with a fresh exploration sample.
                        retry=np.where(done.numpy() & (ci==clip) & (frame+16==t) &
                                       (t+1<sim.ends[ci]) & (np.random.rand(len(t))<.55))[0]
                        if len(retry):
                            sim.state[retry],sim.clip[retry],sim.frame[retry]=prev[retry],clip[retry],frame[retry]
                            sim.previous[retry],sim.history[retry]=action[retry],oldh[retry]
                            if bank is not None or turn_restarts is not None:
                                fresh[retry]=False
                    if bank is not None:
                        bank.restart(sim,np.flatnonzero(fresh),landing_starts)
                    if turn_restarts is not None:
                        turn_restarts.restart(sim,np.flatnonzero(fresh),turn_share)
                    if hf is not None and done.any():
                        ids=np.flatnonzero(done.numpy())
                        hf.reset(ids,sim.state[ids,1:30],sim.clip[ids],sim.frame[ids])
                    rewards.append(reward);masks.append(~done)
                f=pol.inputs(sim.history,sim.inputs()[1])
                bootstrap=val(f).flatten()
                gae=torch.zeros_like(bootstrap)
                adv=[]
                for r,mask,v in reversed(list(zip(rewards,masks,vals))):
                    gae=r+.99*mask*bootstrap-v+.99*.95*mask*gae
                    adv.append(gae);bootstrap=v
                advantage=torch.cat(adv[::-1]);returns=advantage+torch.cat(vals)
                advantage=(advantage-advantage.mean())/(advantage.std()+1.e-8)
            x,a,old=map(torch.cat,(xs,ys,logs))
            anchor_mean=anchor(x) if anchor is not None else None
            for _ in range(4):
                for ix in torch.randperm(len(x)).split(384):
                    mean=pol.head(x[ix])
                    ratio=(Normal(mean,.12).log_prob(a[ix]).sum(-1)-old[ix]).clamp(-10,10).exp()
                    loss=-torch.minimum(ratio*advantage[ix],ratio.clamp(.82,1.18)*advantage[ix]).mean()+.05*mean.square().mean()
                    if anchor_mean is not None:
                        loss+=anchor_weight*(mean-anchor_mean[ix]).square().mean()
                    opt.zero_grad();loss.backward()
                    nn.utils.clip_grad_norm_(pol.head.parameters(),.6,error_if_nonfinite=True);opt.step()
                    loss=(val(x[ix]).flatten()-returns[ix]).square().mean()
                    vo.zero_grad();loss.backward()
                    nn.utils.clip_grad_norm_(val.parameters(),1.,error_if_nonfinite=True);vo.step()
            if update%25==0:
                if bank is not None:
                    atomic_json(directory/'landing-starts.json',dict(updates=update,captured=bank.captured,
                                restarts=bank.restarted,bank_sizes=[len(q) for q in bank.bank]))
                if turn_restarts is not None:
                    atomic_json(directory/'turn-restarts.json',dict(update=update,count=turn_restarts.restarted))
                print(update,torch.cat(rewards).mean().item(),int((~torch.cat(masks)).sum()),flush=True)
                atomic_save(dict(parent=PARENT_SHA,step=update,head=pol.head.state_dict(),**pol.settings()), directory/f'{update}.pt')
    finally:
        sim.workers.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['train','evaluate'])
    p.add_argument('step',type=int,nargs='+')
    p.add_argument('--tracking',action='store_true')
    p.add_argument('--recovery',action='store_true')
    p.add_argument('--impact',action='store_true')
    p.add_argument('--slip-speed-weight',type=float)
    p.add_argument('--reload-weight',type=float,default=0.)
    p.add_argument('--solver-contacts',action='store_true')
    p.add_argument('--solver-speed',action='store_true')
    p.add_argument('--touchdown-weight',type=float,default=0.)
    p.add_argument('--actor-lr',type=float)
    p.add_argument('--roll-weight',type=float)
    p.add_argument('--pose-weight',type=float,default=16.)
    p.add_argument('--anchor-weight',type=float,default=0.)
    p.add_argument('--landing-weight',type=float,default=0.)
    p.add_argument('--hf-weight',type=float,default=0.)
    p.add_argument('--landing-starts',type=float,default=0.)
    p.add_argument('--start-height-weight',type=float,default=0.)
    p.add_argument('--support-pose-weight',type=float,default=0.)
    p.add_argument('--last-layer-only',action='store_true')
    p.add_argument('--turn-bank',type=Path)
    p.add_argument('--turn-group',choices=['hard','uniform'],default='hard')
    p.add_argument('--turn-share',type=float,default=.5)
    p.add_argument('--leg-rows',choices=['all','coronal','yaw'],default='all')
    p.add_argument('--landing-time',choices=['impact','approach'],default='approach')
    p.add_argument('--seed',type=int,default=512052)
    p.add_argument('--from-head',type=Path)
    p.add_argument('--run',default=None)
    args=p.parse_args()
    if args.turn_bank is not None and (not args.recovery or args.landing_starts or not 0<args.turn_share<=1):
        p.error('--turn-bank needs recovery mode, a share in (0,1] and an independent reset comparison')
    if args.leg_rows!='all' and not args.last_layer_only:
        p.error('--leg-rows requires --last-layer-only')
    if not np.isfinite(args.support_pose_weight) or args.support_pose_weight<0 or (args.support_pose_weight and not args.solver_contacts):
        p.error('--support-pose-weight requires solver contacts and a finite nonnegative value')
    if not np.isfinite(args.start_height_weight) or args.start_height_weight<0:
        p.error('--start-height-weight must be finite and nonnegative')
    if not 0<=args.landing_starts<=1 or (args.landing_starts and not (args.recovery and args.solver_contacts)):
        p.error('--landing-starts requires recovery and solver contacts and must be in [0,1]')
    if not np.isfinite(args.hf_weight) or args.hf_weight<0:
        p.error('--hf-weight must be finite and nonnegative')
    if not np.isfinite(args.landing_weight) or args.landing_weight<0 or (args.landing_weight and not args.solver_contacts):
        p.error('--landing-weight requires solver contacts and a finite nonnegative value')
    if not np.isfinite(args.anchor_weight) or args.anchor_weight<0 or (args.anchor_weight and args.from_head is None):
        p.error('--anchor-weight needs a starting head and a finite nonnegative weight')
    if args.roll_weight is not None and (not np.isfinite(args.roll_weight) or args.roll_weight<0):
        p.error('--roll-weight must be finite and nonnegative')
    if not np.isfinite(args.pose_weight) or args.pose_weight<0:
        p.error('--pose-weight must be finite and nonnegative')
    if args.actor_lr is not None and (not np.isfinite(args.actor_lr) or args.actor_lr<=0):
        p.error('--actor-lr must be finite and positive')
    if args.slip_speed_weight is not None and (not args.impact or not np.isfinite(args.slip_speed_weight) or args.slip_speed_weight<0):
        p.error('--slip-speed-weight requires --impact and a finite nonnegative value')
    if not np.isfinite(args.reload_weight) or args.reload_weight<0 or (args.reload_weight and not args.impact):
        p.error('--reload-weight requires --impact and a finite nonnegative value')
    if not np.isfinite(args.touchdown_weight) or args.touchdown_weight<0 or (args.touchdown_weight and not args.solver_contacts):
        p.error('--touchdown-weight requires solver contacts and a finite nonnegative value')
    if args.solver_speed and not args.solver_contacts:
        p.error('--solver-speed requires --solver-contacts')
    if args.solver_contacts and not args.impact:
        p.error('--solver-contacts requires --impact')
    torch.set_num_threads(1)
    d=OUT/(args.run or ('ppo-tracking' if args.tracking else 'ppo'))
    d.mkdir(exist_ok=True)
    if args.mode=='train':
        assert not any(d.glob('*.pt'))
        train(d,args.step[0],args.tracking,args.from_head,args.recovery,args.impact,3.5 if args.slip_speed_weight is None else args.slip_speed_weight,args.reload_weight,args.solver_contacts,args.solver_speed,args.touchdown_weight,args.actor_lr,args.seed,args.pose_weight,args.anchor_weight,args.landing_weight,args.landing_time,args.hf_weight,args.landing_starts,args.start_height_weight,args.support_pose_weight,args.last_layer_only,args.roll_weight,args.leg_rows,args.turn_bank,args.turn_group,args.turn_share)
    else:
        data=bundle(OUT)
        for step in args.step:
            dest=d/f'eval-{step}'
            dest.mkdir(exist_ok=True)
            actor=NaturalActor(data,args.tracking)
            blob=torch.load(d/f'{step}.pt',weights_only=True)
            assert blob['parent']==PARENT_SHA
            actor.load_head(blob)
            rows=run_cases(actor,data,DEV,dest,record=True)
            atomic_json(dest/'rows.json',rows)
            atomic_json(dest/'metrics.json',{k:measure(dest,k) for k in DEV})
            print(step,[(r['steps'],round(r['foot_slip_mean_m_s'],3)) for r in rows.values()],flush=True)


if __name__=='__main__':
    main()

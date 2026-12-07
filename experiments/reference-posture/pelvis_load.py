"""Restore pelvis roll through the loaded hip after support-leg height tracking."""
import argparse
import torch
import numpy as np

from pole_task.physics_student import angle_delta
from supermimic.robot import normalize_quat,quat_apply,quat_inverse
from refine import NaturalActor
from screen import OUT,DEV,atomic_json,bundle,run_cases,measure
from start_height import measures
from support_height import support_features


def pelvis_error(h,g):
    up=-h[:,-1,47:50]
    visible=g.reshape(-1,10,57)[:,:2,3:7]
    desired=quat_apply(quat_inverse(normalize_quat(visible)),up[:,None].expand(-1,2,-1))
    roll=torch.atan2(desired[:,:,1],desired[:,:,2])
    current_reference=roll[:,0]-angle_delta(roll[:,1],roll[:,0])
    return angle_delta(torch.atan2(up[:,1],up[:,2]),current_reference)


class LoadRoll(torch.nn.Module):
    def __init__(self,actor,gain):
        super().__init__()
        self.actor=actor
        self.gain=gain

    def reset(self,seed=None):
        self.actor.reset(seed)

    def forward(self,h,g):
        u=self.actor(h,g)
        left=(support_features(h)@self.actor.support_fit).sigmoid()
        correction=(2*self.gain*pelvis_error(h,g)[:,None]*torch.stack([left,1-left],1)).clamp(-.20,.20)
        ids=[1,7]
        u[:,ids]=(u[:,ids]+correction).clamp(self.actor.base.lower[ids],self.actor.base.upper[ids])
        return u


class LimitHipRoll(torch.nn.Module):
    """Attenuate an existing support correction when it would increase pelvis error."""
    def __init__(self, actor, strength):
        super().__init__()
        self.actor = actor
        self.strength = strength

    def reset(self, seed=None):
        self.actor.reset(seed)

    def forward(self, h, g):
        actor = self.actor
        u = actor.prior(h, g)
        residual = actor.head(actor.inputs(h, g))
        base = (u[:, :12]+residual).clamp(actor.base.lower[:12], actor.base.upper[:12])
        legs = actor.leg_action(h, g, u, residual)
        ids = [1, 7]
        delta = legs[:, ids]-base[:, ids]
        # An opposite sign inverts the stance-hip hypothesis for the paired control.
        error = pelvis_error(h, g)[:, None]
        attenuation = (-np.sign(self.strength)*delta.sign()*error/np.deg2rad(3.)).clamp(0,1)
        legs[:, ids] -= abs(self.strength)*attenuation*delta
        return torch.cat((legs,u[:,12:]),1)


class SwingPlacement(torch.nn.Module):
    """Shift the unloaded foot laterally while preserving its nominal roll angle."""
    def __init__(self,actor,angle,release_frames=0):
        super().__init__()
        self.actor=actor
        self.angle=angle
        self.release_frames=release_frames

    def reset(self,seed=None):
        self.actor.reset(seed)

    def forward(self,h,g):
        u=self.actor(h,g)
        if self.release_frames:
            windows=h[:,-(self.release_frames+3):].unfold(1,3,1).transpose(-1,-2)
            p=(support_features(windows.reshape(-1,3,h.shape[-1]))@self.actor.support_fit).sigmoid().reshape(h.shape[0],-1)
            swing=torch.stack((1-p,p),-1).square()
            age=torch.arange(self.release_frames,-1,-1,device=h.device,dtype=h.dtype)/self.release_frames
            taper=1-age.square()*(3-2*age)
            unloaded=(swing*taper[None,:,None]).amax(1)
        else:
            p=(support_features(h)@self.actor.support_fit).sigmoid()
            unloaded=torch.stack((1-p,p),1).square()
        hip=2*self.angle*unloaded*h.new_tensor([1.,-1.])
        delta=torch.stack((hip,-hip),-1).flatten(1)
        ids=[1,5,7,11]
        u[:,ids]=(u[:,ids]+delta).clamp(self.actor.base.lower[ids],self.actor.base.upper[ids])
        return u


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('gain',type=float,nargs='+')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--limit-hip',action='store_true')
    group.add_argument('--swing-placement',action='store_true')
    p.add_argument('--release-frames',type=int,default=0)
    args=p.parse_args()
    if args.limit_hip and not all(-1 <= g <= 1 for g in args.gain):
        p.error('Attenuation must be between -1 and 1')
    if args.swing_placement and not all(abs(g)<=.1 for g in args.gain):
        p.error('The swing-placement probe uses angles up to 0.1 rad')
    if not 0<=args.release_frames<=7 or (args.release_frames and not args.swing_placement):
        p.error('Swing release needs 0 to 7 frames of public history')
    run,source,wrapper=('hip-roll-limit-r36','support-ankle-r26/1030.pt',LimitHipRoll) if args.limit_hip else (
        'support-pelvis-r28','support-hip-r25/100.pt',LoadRoll)
    if args.swing_placement:
        run,source,wrapper='swing-placement-r46','coronal-cross-r45/10100.pt',SwingPlacement
        if args.release_frames:
            run=f'swing-release-r47-{args.release_frames}'
    d=OUT/run;d.mkdir(exist_ok=True);data=bundle(d)
    torch.set_num_threads(1)
    actor=NaturalActor(data,True).eval()
    actor.load_head(torch.load(OUT/source,weights_only=True))
    for gain in args.gain:
        path=d/f'eval-{gain:g}';path.mkdir(exist_ok=True)
        variant=SwingPlacement(actor,gain,args.release_frames) if args.swing_placement else wrapper(actor,gain)
        rows=run_cases(variant.eval(),data,DEV,path,record=True)
        if (args.limit_hip or args.swing_placement) and gain==0:
            head=OUT/source
            for k in DEV:
                with np.load(path/f'{k}.npz') as trial,np.load(head.parent/f'eval-{head.stem}'/f'{k}.npz') as baseline:
                    np.testing.assert_array_equal(trial['actions'],baseline['actions'])
        atomic_json(path/'rows.json',rows)
        atomic_json(path/'metrics.json',{k:measure(path,k) for k in DEV})
        heights={}
        for k in DEV:
            with np.load(path/f'{k}.npz') as f:
                heights[k]=measures(f['state'],f['ref'])
        atomic_json(path/'startup-height.json',heights)
        print(gain,[(r['steps'],round(r['gait']['actual_roll_span_deg'],2),round(r['foot_slip_mean_m_s'],4)) for r in rows.values()],flush=True)

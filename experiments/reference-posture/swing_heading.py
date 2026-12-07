"""Compare equal small hip-yaw feedback on the unloaded leg and the loaded leg."""
import numpy as np
import torch
from torch import nn

from axial_motion import measure as axial
from fit_contact_head import policy_inputs
from heading_probe import correct_heading
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,bundle,digest,measure,run_cases
import mujoco as mj


class Adjustment(nn.Module):
    def __init__(self,support,lower,upper,gain,allocation):
        super().__init__()
        self.register_buffer('support',support)
        self.register_buffer('lower',lower)
        self.register_buffer('upper',upper)
        self.gain=gain;self.allocation=allocation

    def forward(self,h,g,action):
        legs=correct_heading(h,g,action[:,:12],self.support,self.gain,0,self.lower,self.upper,self.allocation)
        return torch.cat((legs,action[:,12:]),dim=1)


class HeadingPolicy(nn.Module):
    def __init__(self,policy,adjust):
        super().__init__()
        self.policy=policy;self.adjust=adjust

    @torch.jit.export
    def reset(self,seed:int=0):
        self.policy.reset(seed)

    def forward(self,h,g):
        return self.adjust(h,g,self.policy(h,g))


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    d=OUT/'swing-heading-r91';d.mkdir(exist_ok=True)
    parent=OUT/'swing-clearance-r89/25-policy.pt'
    base=OUT/'swing-clearance-r89/eval-25'
    data=bundle(d);native=NaturalActor(data,True).eval()
    support_src=OUT/'waist-response-r64/150.pt'
    support=torch.load(support_src,weights_only=True)['support_fit']
    with np.load(base/'straight.npz') as f:
        h,g=policy_inputs(data,data[2]['straight'],torch.from_numpy(f['state'][:-1]))
        actions=torch.from_numpy(f['actions'])
    # Allocation -1 gives a hip the complement of its estimated support share.
    for index,gain,allocation in [(0,0.,-1.),(1,.125,1.),(2,.125,-1.),(3,-.125,-1.)]:
        fn=Adjustment(support,native.base.lower,native.base.upper,gain,allocation).eval()
        adjust=torch.jit.trace(fn,(h[:1],g[:1],actions[:1]),check_trace=False)
        check=adjust(h,g,actions)
        torch.testing.assert_close(check,fn(h,g,actions),atol=1e-6,rtol=1e-6)
        other=[j for j in range(22) if j not in (2,8)]
        torch.testing.assert_close(check[:,other],actions[:,other],rtol=0,atol=0)
        policy=torch.jit.script(HeadingPolicy(torch.jit.load(str(parent)),adjust).eval())
        path=d/f'{index}-policy.pt';tmp=path.with_suffix('.tmp')
        policy.save(str(tmp));tmp.replace(path)
        actor=torch.jit.load(str(path)).eval();out=d/f'eval-{index}';out.mkdir(exist_ok=True)
        rows=run_cases(actor,data,DEV,out,record=True)
        angles={}
        for k in DEV:
            with np.load(out/f'{k}.npz') as f:
                if not gain:
                    with np.load(base/f'{k}.npz') as b:np.testing.assert_array_equal(f['state'],b['state'])
                model=mj.MjModel.from_xml_path(str(out/f'{k}.xml'))
                q=f['state'][:,:29];angles[k]=axial(model,q,f['ref'][:len(q)])
        atomic_json(out/'rows.json',rows);atomic_json(out/'metrics.json',{k:measure(out,k) for k in DEV})
        atomic_json(out/'axial-motion.json',angles)
        atomic_json(d/f'{index}-sources.json',dict(parent_sha=digest(parent),support_sha=digest(support_src),
                    signed_gain=gain,allocation=allocation,policy_sha=digest(path)))
        print(index,[(k,rows[k]['steps'],round(v['pelvis_yaw']['gait_tracking_error_deg'],3)) for k,v in angles.items()],flush=True)


if __name__=='__main__':
    main()

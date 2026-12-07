"""Recover the last root displacement from one reference pose shared by consecutive public previews."""
import numpy as np
import torch

from fit_contact_head import policy_inputs
from screen import OUT,DEV,atomic_json,bundle,digest
from supermimic.robot import normalize_quat,quat_apply,quat_inverse,quat_mul


def root_delta(previous_goal,goal):
    # Both reference positions describe the same world point, expressed in two root frames.
    previous=previous_goal[:,57:114]
    current=goal[:,:57]
    to_current=quat_mul(normalize_quat(current[:,3:7]),quat_inverse(normalize_quat(previous[:,3:7])))
    return quat_apply(to_current,previous[:,:3])-current[:,:3]


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    d=OUT/'public-velocity-r82';d.mkdir(exist_ok=True)
    data=bundle(d);out={}
    for name in DEV:
        rows=[]
        for directory in [OUT/'waist-validated-r65/five',*[OUT/f'landing-pulse-r74-{s}' for s in (888501,888511,888521,888531)]]:
            with np.load(directory/f'{name}.npz') as f:
                state=torch.from_numpy(f['state'][:-1])
            h,g=policy_inputs(data,data[2][name],state)
            q=normalize_quat(state[1:,3:7]);inv=quat_inverse(q)
            delta=root_delta(g[:-1],g[1:])
            exact=quat_apply(inv,state[1:,:3]-state[:-1,:3])
            torch.testing.assert_close(delta,exact,atol=2e-6,rtol=3e-5)
            estimate=quat_apply(q,delta)/.02
            reference=quat_apply(q,3*g[1:,29:32])
            true=state[1:,29:32]
            def rms(x):
                return float(x[:,:2].square().sum(1).mean().sqrt())
            rows.append(dict(source=digest(directory/f'{name}.npz'),frames=len(delta),
                             max_displacement_abs_m=float((delta-exact).abs().max()),
                             average_velocity_error_m_s=rms(estimate-quat_apply(q,exact)/.02),
                             instantaneous_error_m_s=rms(estimate-true),reference_prediction_error_m_s=rms(reference-true)))
        out[name]=rows
        print(name,max(r['max_displacement_abs_m'] for r in rows),
              np.round([np.mean([r[k] for r in rows]) for k in ('instantaneous_error_m_s','reference_prediction_error_m_s')],4),flush=True)
    atomic_json(d/'validation.json',out)


if __name__=='__main__':
    main()

"""Freeze the selected damping law and test it on each of the two fixed parent policies."""
import json
import shutil

import torch

from ankle_calibrate import Support
from ankle_damping import AnkleDamping
from refine import NaturalActor
from screen import DEV,OUT,atomic_json,bundle,digest,measure,run_cases
from joint_smoothness import measure as joint_measure


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    fit=OUT/'ankle-calibration-r86'
    selection=json.loads((fit/'selection.json').read_text())
    training=json.loads((fit/'training.json').read_text())
    assert selection['training_sha']==digest(fit/'training.json') and selection['winner']
    swing,stance=selection['gains']
    assert [swing,stance]==training['source']['gains'][selection['winner']]
    for run,parent in [('ankle-selected-r86','landing-reviewed-r78/policy.pt'),
                       ('clearance-damping-r90','swing-clearance-r89/25-policy.pt')]:
        d=OUT/run;d.mkdir(exist_ok=True);data=bundle(d)
        dest=d/'100-policy.pt';tmp=d/'100-policy.tmp';source=OUT/parent
        if run=='ankle-selected-r86':
            assert digest(source)==training['source']['parent']
            shutil.copy2(fit/'selected-policy.pt',tmp)
        else:
            support_source=OUT/'waist-response-r64/150.pt'
            assert training['source']['support_source']==digest(support_source)
            w=torch.load(support_source,weights_only=True)['support_fit']
            shares=torch.jit.trace(Support(w),(torch.zeros(1,10,78),)).eval()
            bounds=NaturalActor(data,True).eval().base
            actor=AnkleDamping(torch.jit.load(str(source)),swing,data[0].action_scale,bounds.lower,bounds.upper,shares,stance)
            torch.jit.script(actor.eval()).save(str(tmp))
        tmp.replace(dest)
        actor=torch.jit.load(str(dest)).eval()
        out=d/'eval-100';out.mkdir(exist_ok=True)
        rows=run_cases(actor,data,DEV,out,record=True)
        atomic_json(out/'rows.json',rows)
        atomic_json(out/'metrics.json',{k:measure(out,k) for k in DEV})
        atomic_json(out/'joint-smoothness.json',{k:joint_measure(out/f'{k}.npz') for k in DEV})
        atomic_json(d/'100-sources.json',dict(parent_sha=digest(source),policy_sha=digest(dest),
                    selection_sha=digest(fit/'selection.json'),swing_s=swing,stance_s=stance))
        print(run,[r['steps'] for r in rows.values()],flush=True)


if __name__=='__main__':
    main()

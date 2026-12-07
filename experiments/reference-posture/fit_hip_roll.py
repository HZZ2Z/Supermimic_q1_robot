"""Distill a startup/steady hip-roll tradeoff into two existing action rows."""
import numpy as np
import torch

from fit_contact_head import fit, policy_inputs
from refine import NaturalActor
from screen import DEV, OUT, atomic_json, bundle, digest
from supermimic.checkpoint import atomic_save


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    src = OUT / 'support-ankle-r26/1030.pt'
    donor = OUT / 'support-hip-roll-r34/0.pt'
    d = OUT / 'hip-roll-distill-r35'
    d.mkdir(exist_ok=True)
    data = bundle(d)
    parent, weak = (NaturalActor(data, True).eval() for _ in range(2))
    blob = torch.load(src, weights_only=True)
    parent.load_head(blob)
    weak.load_head(torch.load(donor, weights_only=True))
    kept = [i for i in range(22) if i not in (1, 7)]
    traces = [src.parent/'eval-1030', donor.parent/'eval-0',
              OUT/'slip-local-data-r19-653001/training-traces',
              OUT/'slip-local-data-r19-653011/training-traces']
    samples = {name: [] for name in DEV}
    sources = {}
    for trace in traces:
        for name in DEV:
            case = data[2][name]
            assert case.split in ('train', 'retention')
            path = trace / f'{name}.npz'
            sources[str(path.relative_to(OUT))] = digest(path)
            with np.load(path) as f:
                states = torch.from_numpy(f['state'][:-1])
                h, g = policy_inputs(data, case, states)
                strong, mild = parent(h, g), weak(h, g)
                if trace == traces[0] or trace == traces[1]:
                    recorded = strong if trace == traces[0] else mild
                    torch.testing.assert_close(recorded, torch.from_numpy(f['actions']), atol=3e-4, rtol=1e-4)
            torch.testing.assert_close(strong[:, kept], mild[:, kept], atol=0, rtol=0)
            x = parent.head[:-1](parent.inputs(h, g)).double().numpy()
            # The clock labels the training examples only. The exported actor sees its usual inputs.
            t = np.arange(len(x))
            ramp = np.clip((t-25)/25, 0, 1)
            y = (mild[:, :12]-strong[:, :12]).double().numpy() * ramp[:, None]
            # Give startup and steady walking comparable influence on each fitted route.
            index = np.r_[t, np.resize(t[:25], len(t)//2)]
            samples[name].append((x[index], y[index], x, y))
    def train(names):
        return fit([(x,y) for name in names for x,y,_,_ in samples[name]])
    cv = {}
    for name in DEV:
        w,b = train([k for k in DEV if k != name])
        actual, target, opening = [], [], []
        for _,_,x,y in samples[name]:
            actual.append((x@w+b)[:,[1,7]])
            target.append(y[:,[1,7]])
            opening.append(np.arange(len(x))<25)
        pred, y, early = map(np.concatenate,(actual,target,opening))
        cv[name] = dict(early_action_rms=float(np.mean(pred[early]**2)**.5),
                        later_baseline_rms=float(np.mean(y[~early]**2)**.5),
                        later_fit_rms=float(np.mean((pred[~early]-y[~early])**2)**.5))
    w,b = train(DEV)
    assert np.isfinite(w).all() and np.isfinite(b).all()
    assert not np.any(w[:,[i for i in range(12) if i not in (1,7)]])
    atomic_json(d/'fit.json', dict(parent_sha256=digest(src), donor_sha256=digest(donor),
                                   traces=sources, leave_one_route_out=cv))
    for pct in (40, 75, 100):
        head = dict(blob['head'])
        for key,delta in [('4.weight', w.T), ('4.bias', b)]:
            head[key] = head[key] + torch.as_tensor(delta, dtype=head[key].dtype)*(pct/100)
        atomic_save(dict(blob, head=head), d/f'{pct}.pt')
        atomic_json(d/f'{pct}-sources.json', dict(fit_sha256=digest(d/'fit.json'), fraction=pct/100))
    print(cv, flush=True)


if __name__ == '__main__':
    main()

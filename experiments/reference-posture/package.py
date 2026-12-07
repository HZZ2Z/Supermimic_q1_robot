"""Export the whole controller, including the student base actor and joint limits."""
import argparse
import torch
from refine import NaturalActor
from screen import OUT, bundle, digest, PARENT_SHA, atomic_json

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('step',type=int)
    args=p.parse_args()
    torch.set_num_threads(1)
    d=OUT/args.run
    src=d/f'{args.step}.pt'
    dest=d/f'{args.step}-policy.pt'
    actor=NaturalActor(bundle(OUT),True).eval()
    blob=torch.load(src,weights_only=True)
    assert blob['parent']==PARENT_SHA
    actor.load_head(blob)
    torch.manual_seed(17)
    def inputs(count):
        h=torch.randn(count,10,78)*.2
        h[:,:,49]=-1.
        g=torch.randn(count,10,57)*.2
        g[:,:,3]=1.
        return h,g.flatten(1)
    with torch.no_grad():
        sample=inputs(1)
        model=torch.jit.trace(actor,sample,check_inputs=[inputs(1)])
        # The public adapter calls one policy for one robot, one decision at a time.
        from io import BytesIO
        encoded=BytesIO()
        torch.jit.save(model,encoded)
        encoded.seek(0)
        restored=torch.jit.load(encoded)
        for _ in range(6):
            x=inputs(1)
            torch.testing.assert_close(restored(*x),actor(*x),rtol=1e-6,atol=1e-6)
        temp=dest.with_suffix('.tmp')
        temp.write_bytes(encoded.getvalue())
        temp.replace(dest)
    atomic_json(d/f'{args.step}-export.json',dict(source_sha256=digest(src),base_sha256=PARENT_SHA,
                policy_sha256=digest(dest),public_inputs=[list(t.shape) for t in sample]))

"""Check the achieved shoe clearance on identical reference-defined swing frames."""
import mujoco as mj
import numpy as np

from reference_support import measure
from screen import DEV,OUT,atomic_json,digest


def main():
    runs={'R65':'waist-validated-r65/five','R70':'waist-confirm-r70/eval-100',
          'R78':'landing-reviewed-r78/five','R88':'clearance-stream-r88/eval-25','R89':'swing-clearance-r89/eval-25'}
    result={}
    for name in DEV:
        src=OUT/runs['R65']
        model=mj.MjModel.from_xml_path(str(src/f'{name}.xml'))
        with np.load(src/f'{name}.npz') as f:q=f['ref']
        ref=measure(model,q)
        frame=np.arange(len(q))[:,None]
        z=ref[:,:,0];v=abs(ref[:,:,1])
        swing=(frame>=25)&(frame<len(q)-25)&(v>.4)&(v[:,::-1]<.25)&(z-z[:,::-1]<.012)
        assert swing.any()
        route={}
        for tag,run in runs.items():
            path=OUT/run/f'{name}.npz'
            with np.load(path) as f:
                assert np.array_equal(q,f['ref']) and len(f['state'])==len(q)
                actual=measure(model,f['state'][:,:29])
            height=actual[:,:,0];diff=height-height[:,::-1]
            near=swing & (height<=.002)
            route[tag]=dict(trace_sha=digest(path),foot_frames=int(swing.sum()),
                mean_height_mm=float(1000*height[swing].mean()),relative_height_mm=float(1000*diff[swing].mean()),
                near_floor_frames=int(near.sum()),fast_near_floor_frames=int((near & (abs(actual[:,:,1])>.4)).sum()))
        result[name]=route
        print(name,[(tag,round(v['mean_height_mm'],2),v['fast_near_floor_frames'],v['foot_frames']) for tag,v in route.items()])
    atomic_json(OUT/'swing-clearance-r89/clearance-replay.json',result)


if __name__=='__main__':
    main()

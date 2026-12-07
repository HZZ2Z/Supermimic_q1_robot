"""Measure whether the reference shoe is near the floor when physics loads it."""
import json

import mujoco as mj
import numpy as np

from screen import OUT,atomic_json


def sole_cloud(model,body):
    vertices=[];radii=[]
    for i in np.flatnonzero(model.geom_bodyid==body):
        if not (model.geom_contype[i] or model.geom_conaffinity[i]):continue
        if model.geom_type[i]==mj.mjtGeom.mjGEOM_SPHERE:
            vertices.append(model.geom_pos[i:i+1]);radii.append(model.geom_size[i:i+1,0])
        elif model.geom_type[i]==mj.mjtGeom.mjGEOM_MESH:
            mesh=model.geom_dataid[i];a=model.mesh_vertadr[mesh];n=model.mesh_vertnum[mesh]
            rotation=np.empty(9);mj.mju_quat2Mat(rotation,model.geom_quat[i])
            points=model.mesh_vert[a:a+n]@rotation.reshape(3,3).T+model.geom_pos[i]
            vertices.append(points);radii.append(np.zeros(n))
        else:
            raise ValueError(f'Unexpected sole geometry {model.geom_type[i]}')
    return np.concatenate(vertices),np.concatenate(radii)


def measure(model,poses):
    data=mj.MjData(model)
    feet=[model.body(side+'_ankle_roll_link').id for side in ('left','right')]
    clouds=[sole_cloud(model,id_) for id_ in feet]
    floor=model.geom('floor').id
    previous=None;rows=[]
    for pose in poses:
        data.qpos[:]=pose;mj.mj_kinematics(model,data)
        floor_z=data.geom_xpos[floor,2]
        rots=data.xmat[feet].reshape(2,3,3).copy();pos=data.xpos[feet].copy()
        w,x,y,z=pose[3:7]
        yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        forward=np.array([np.cos(yaw),np.sin(yaw)])
        row=[]
        for side,(cloud,radius) in enumerate(clouds):
            vertical=rots[side,2,:]
            zs=cloud@vertical+pos[side,2]-radius
            ix=int(np.argmin(zs))
            local=cloud[ix]-radius[ix]*vertical
            point=pos[side]+rots[side]@local
            assert abs(point[2]-zs[ix])<1e-6
            if previous is None:
                speed=0.
            else:
                old=previous[0][side]+previous[1][side]@local
                speed=float((point-old)[:2]@forward/.02)
            row.append((point[2]-floor_z,speed))
        rows.append(row)
        previous=pos,rots
    return np.asarray(rows)


def main():
    d=OUT/'reference-landing-r79'
    result={}
    for file in sorted(d.glob('*-[0-9]*.json')):
        report=json.loads(file.read_text());name=report['case']
        model=mj.MjModel.from_xml_path(str(d/f'{name}.xml'))
        with np.load(OUT/f'waist-validated-r65/five/{name}.npz') as f:
            q=f['ref']
        geom=measure(model,q)
        at=[]
        for record in report['seeds'].values():
            assert record['completed']
            for e in record['events']:
                k=round(e['frame']);side=e['foot']
                z,v=geom[k,side]
                at.append(dict(height_m=z,other_m=geom[k,1-side,0],lowest_forward_m_s=v,other_forward_m_s=geom[k,1-side,1],
                               actual_forward_m_s=e['actual_forward_m_s'],reference_same_point_m_s=e['reference_forward_m_s'][4]))
        if not at:continue
        h=np.array([r['height_m'] for r in at]);other=np.array([r['other_m'] for r in at])
        low=geom[1:,:,0]<=.01
        moving=np.array([abs(row['lowest_forward_m_s'])>.4 and abs(row['other_forward_m_s'])<.25 for row in at])
        result[name]=dict(starts=len(report['seeds']),events=len(at),ground_threshold_m=.01,
                          height_median_m=float(np.median(h)),height_p10_p90_m=np.quantile(h,[.1,.9]).tolist(),
                          within_1cm=int((h<=.01).sum()),within_2cm=int((h<=.02).sum()),
                          higher_than_other_by_2cm=int((h-other>.02).sum()),
                          reference_lowest_forward_median_m_s=float(np.median([row['lowest_forward_m_s'] for row in at])),
                          below_floor_by_1cm=int((h<-.01).sum()),moving_foot_opposite_slow=int(moving.sum()),
                          moving_below_slower_foot_by_1cm=int((moving & (h<other-.01)).sum()),
                          moving_relative_height_median_m=float(np.median((h-other)[moving])) if moving.any() else None,
                          whole_reference_near_floor_foot_frames=int(low.sum()),
                          whole_reference_near_floor_speed_median_m_s=float(np.median(abs(geom[1:,:,1][low]))) if low.any() else None)
        print(name,result[name],flush=True)
    atomic_json(d/'reference-support.json',result)


if __name__=='__main__':
    main()

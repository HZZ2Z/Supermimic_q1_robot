"""Read floor/foot contact forces and relative tangent velocities from the physics solver."""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

SLOTS = 12
WIDTH = 2*SLOTS*7


def instrument(directory, case_id, base, *, positions=False):
    tree = ET.parse(directory/f"loaded-{case_id}.xml")
    sensor = tree.find("sensor")
    # Keep the eight legacy position and eight touch sensors at the end for existing rewards.
    insertion = len(sensor)-16
    for i,side in enumerate(("left","right")):
        element = ET.Element("contact", name=f"floor_{side}", geom1="floor",
                             body2=f"{side}_ankle_roll_link", num=str(SLOTS),
                             data="found force linvel", reduce="maxforce")
        sensor.insert(insertion+i, element)
    if positions:
        # The matching reduction sorts both signals by normal force; slot zero is the peak.
        for i,side in enumerate(("left","right")):
            element=ET.Element("contact",name=f"floor_point_{side}",geom1="floor",
                               body2=f"{side}_ankle_roll_link",num="1",data="pos",reduce="maxforce")
            sensor.insert(insertion+i,element)
    path = directory/f"contact-{case_id}.xml"
    tree.write(path)
    model = mujoco.MjModel.from_xml_path(str(path))
    for key in ("actuator_ctrllimited","actuator_forcelimited","actuator_forcerange",
                "actuator_biastype","actuator_gainprm","actuator_biasprm"):
        getattr(model,key)[:]=getattr(base,key)
    model.opt.timestep=base.opt.timestep
    assert model.nsensordata==base.nsensordata+WIDTH+(6 if positions else 0)
    assert model.sensor("floor_left").adr[0]==model.nsensordata-32-WIDTH
    return model


def measured(sensors, *, with_load=False):
    raw=sensors[:,:,-32-WIDTH:-32].reshape(*sensors.shape[:2],2,SLOTS,7)
    if raw[...,0].max()>SLOTS:
        raise ValueError("Foot contact sensor truncated a contact")
    normal=np.maximum(raw[...,1],0.)
    load=normal.sum(-1)
    speed=(np.linalg.norm(raw[...,5:7],axis=-1)*normal).sum(-1)/np.maximum(load,1.e-8)
    if with_load:
        return load>10.,speed,load
    return load>10.,speed

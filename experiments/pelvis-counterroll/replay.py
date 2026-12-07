"""Original-speed 50 Hz replays from recorded closed-loop states."""
import json

import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from motion import OUT,BASE,trace


def render(case, new, gain=None, *, output=OUT, control=None, label=None,
           baseline=BASE, baseline_label="原版 0.125", control_label="等轮 PPO · 零权重", bounds=None, azimuth_offset=202):
    with np.load(baseline/f'{case}.npz') as b,np.load(new/f'{case}.npz') as c:
        assert np.array_equal(b['ref'],c['ref'])
        tracks=[b['ref'],b['state'][:,:29],c['state'][:,:29]]
    labels=['参考动作',baseline_label,label or f'0.125 + 骨盆反向补偿 {gain:g}']
    if control is not None:
        with np.load(control/f'{case}.npz') as zero:
            assert np.array_equal(zero['ref'],tracks[0])
            tracks.insert(2,zero['state'][:,:29])
        labels.insert(2,control_label)
    else:
        if bounds is None:
            assert len(set(map(len,tracks)))==1
        else:
            assert all(len(q)>=bounds[1] for q in tracks)
    ref=tracks[0]
    model=mj.MjModel.from_xml_path(str(new/f'{case}.xml'))
    model.vis.quality.offsamples=1
    data=mj.MjData(model)
    traces=[trace(q,ref,model) for q in tracks]
    camera=mj.MjvCamera()
    camera.type=mj.mjtCamera.mjCAMERA_FREE
    camera.distance,camera.elevation=1.48,-9
    heading=np.rad2deg(gaussian_filter1d(np.unwrap(Rotation.from_quat(ref[:,3:7],scalar_first=True).as_euler('ZYX')[:,0]),20))
    w,h=320,256
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',15)
    begin,end=(0,len(ref)) if bounds is None else bounds
    assert 0 <= begin < end <= len(ref)
    stem=case if bounds is None else f'{case}-{begin:04d}-{end:04d}'
    path=output/f'{stem}.mp4'
    pending=output/f'{stem}.partial.mp4'
    writer=ff.write_frames(str(pending),(len(tracks)*w,h+56),fps=50,quality=8,macro_block_size=1)
    writer.send(None)
    sample=[]
    try:
        with mj.Renderer(model,height=h,width=w) as renderer:
            for t in range(begin,end):
                im=Image.new('RGB',(len(tracks)*w,h+56),'#17232c')
                draw=ImageDraw.Draw(im)
                camera.lookat[:]=[*ref[t,:2],.40]
                camera.azimuth=heading[t]+azimuth_offset
                for i,(q,tr,label) in enumerate(zip(tracks,traces,labels)):
                    frame=min(t,len(q)-1)
                    data.qpos[:]=q[frame]
                    mj.mj_kinematics(model,data)
                    mj.mj_comPos(model,data)
                    mj.mj_camlight(model,data)
                    renderer.update_scene(data,camera=camera)
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=False
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION]=False
                    im.paste(Image.fromarray(renderer.render()),(w*i,28))
                    draw.text((w*i+8,2),f'{label}    {t*.02:.2f}s' if t<len(q) else f'{label} · 回合结束',font=font,fill='white')
                    draw.text((w*i+8,h+30),f'头部侧倾 {tr[frame,0]:+.1f}°　肩高差 {tr[frame,1]:+.1f} cm',font=font,fill='white')
                writer.send(np.asarray(im))
                if t in (29,115,154):
                    sample.append(im)
    finally:
        writer.close()
    assert ff.count_frames_and_secs(str(pending))[0]==end-begin
    pending.replace(path)
    if not sample:
        return
    sheet=Image.new('RGB',(len(tracks)*w,len(sample)*(h+56)))
    for i,im in enumerate(sample):
        sheet.paste(im,(0,i*(h+56)))
    sheet.save(output/f'{stem}-frames.jpg',quality=87)


if __name__=='__main__':
    for name in ('straight','nominal-01'):
        render(name, OUT/'five', json.loads((OUT/'lock.json').read_text())['gain'])

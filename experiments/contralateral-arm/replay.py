"""Frame-synchronous side-oblique comparison with the paired Q1 motion."""
import json
from pathlib import Path
import sys

import imageio_ffmpeg as ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
from pole_task import ROOT

OUT=ROOT/'outputs/arm-coordination-1205'


def render(gain):
    dest=OUT/'replays'/gain
    dest.mkdir(parents=True,exist_ok=True)
    parent=OUT/'g0.00'
    candidate=OUT/gain
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    result={}
    for case in ('nominal-01','straight','left_turn'):
        with np.load(parent/f'{case}.npz') as a, np.load(candidate/f'{case}.npz') as b:
            assert np.array_equal(a['ref'],b['ref'])
            ref=a['ref']
            tracks=[ref,a['state'][:,:29],b['state'][:,:29]]
        headings=np.unwrap(Rotation.from_quat(ref[:,3:7],scalar_first=True).as_euler('ZYX')[:,0])
        headings=np.rad2deg(gaussian_filter1d(headings,8))
        scene=mj.MjModel.from_xml_path(str(parent/f'{case}.xml'))
        data=mj.MjData(scene)
        camera=mj.MjvCamera()
        camera.type=mj.mjtCamera.mjCAMERA_FREE
        camera.distance,camera.elevation=1.36,-8
        width,height=384,336
        video=dest/f'{case}.mp4'
        writer=ffmpeg.write_frames(str(video),(3*width,416),fps=25,quality=8,macro_block_size=1)
        writer.send(None)
        samples=[]
        try:
            with mj.Renderer(scene,height=height,width=width) as renderer:
                for t in range(0,len(ref),2):
                    im=Image.new('RGB',(3*width,416),'#17232c')
                    draw=ImageDraw.Draw(im)
                    camera.lookat[:]=[ref[t,0],ref[t,1],.36]
                    camera.azimuth=headings[t]+244
                    for i,(label,poses) in enumerate(zip(('Reference','Waist 0.125','Waist + arm coupling'),tracks)):
                        frame=min(t,len(poses)-1)
                        pose=poses[frame]
                        data.qpos[:]=pose
                        mj.mj_forward(scene,data)
                        renderer.update_scene(data,camera=camera)
                        x=i*width
                        im.paste(Image.fromarray(renderer.render()),(x,32))
                        draw.text((x+8,6),f'{label}    {t*.02:.2f} s',font=font,fill='white')
                        label=(f'L shoulder {np.rad2deg(pose[21]):+5.1f} deg    R hip {np.rad2deg(pose[13]):+5.1f} deg'
                               if t<len(poses) else 'Episode ended')
                        draw.text((x+8,378),label,font=font,fill='white')
                    writer.send(np.asarray(im))
                    if t in (50,58,66,74,82,90):
                        samples.append(im.resize((864,312)))
        finally:
            writer.close()
        frames,seconds=ffmpeg.count_frames_and_secs(str(video))
        assert frames==(len(ref)+1)//2 and len(samples)==6
        sheet=Image.new('RGB',(864,312*len(samples)))
        for i,im in enumerate(samples):
            sheet.paste(im,(0,312*i))
        sheet.save(dest/f'{case}-stride.jpg',quality=90)
        result[case]={'frames':frames,'seconds':seconds,'trajectory_frames':list(map(len,tracks))}
        print(case,result[case],flush=True)
    (dest/'alignment.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    render(sys.argv[1])

"""Aligned force, commanded hip motion and torso response at selected strides."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
import numpy as np

out=Path(__file__).resolve().parents[2]/'outputs/landing-response-1205'
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
for route in json.loads((out/'events.json').read_text()):
    name=route['case']
    z=np.load(out/f'{name}-aligned.npz')
    fig,axes=plt.subplots(4,3,figsize=(12,8.4),sharex=True,sharey='row')
    for col,event in enumerate(route['records']):
        landing=event['t_land']
        ts=np.arange(len(z['substep']))*.002-landing
        tc=np.arange(len(z['act']))*.02-landing
        scope=(ts>=-.18)&(ts<=.36)
        ctrl=(tc>=-.20)&(tc<=.38)
        ax=axes[0,col]
        for side,label,color in ((0,'左脚','#a73c42'),(1,'右脚','#225888')):
            ax.plot(ts[scope]*1000,z['substep'][scope,side],label=label,color=color,lw=1.2)
        ax.set_title(f"左脚落地 {landing:.3f} s   抖动峰 {event['lag_ms']:+d} ms",fontsize=11)
        for ix,label,color in ((1,'左髋侧摆','#a73c42'),(7,'右髋侧摆','#225888')):
            axes[1,col].step(tc[ctrl]*1000,z['command_hp'][ctrl,ix],where='post',label=label,color=color,lw=1.2)
        axes[2,col].plot(ts[scope]*1000,z['head_hp'][scope],color='#6742a2',label='头部侧倾')
        axes[2,col].axvline(event['lag_ms'],color='#9e7c46',ls=':',lw=1)
        axes[3,col].plot(ts[scope]*1000,z['shoulder_hp'][scope],color='#1b795b',label='两肩高度差')
        axes[3,col].axvline(event['lag_ms'],color='#9e7c46',ls=':',lw=1)
        axes[3,col].set_xlabel('距落地时间（ms）')
        for ax in axes[:,col]:
            ax.axvline(0,color='#1c2226',lw=.9,ls='--')
            ax.set_xlim(-180,360)
            ax.grid(alpha=.15)
            ax.spines[['right','top']].set_visible(False)
    axes[0,0].set_ylabel('脚底法向力（N）')
    axes[1,0].set_ylabel('髋侧摆目标角\n4 Hz 以上（°）')
    axes[2,0].set_ylabel('头部侧倾\n4 Hz 以上（°）')
    axes[3,0].set_ylabel('两肩高度差\n4 Hz 以上（cm）')
    for ax in axes[:,0]:
        ax.legend(fontsize=8,loc='upper left',frameon=False)
    fig.suptitle(('直行' if name=='straight' else '标准绕杆')+' · 原 0.125 版的三个最大独立抖动峰')
    fig.tight_layout()
    fig.savefig(out/f'{name}-对齐.png',dpi=130)
    plt.close(fig)

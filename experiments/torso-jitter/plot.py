"""Matched 4 Hz high-pass head and shoulder signals over the same gait interval."""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import mujoco
import numpy as np
from scipy.signal import butter,sosfiltfilt

root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'experiments/pelvis-counterroll'))
from motion import trace,BASE

out=root/'outputs/torso-jitter-1205'
selection=json.loads((out/'lock.json').read_text())
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
fig,axes=plt.subplots(2,2,figsize=(10,5.3),sharex=True,sharey='row')
for col,(case,title) in enumerate((('straight','直行'),('nominal-01','标准绕杆'))):
    axes[0,col].set_title(title,loc='left')
    model=mujoco.MjModel.from_xml_path(str(BASE/f'{case}.xml'))
    for label,d,key,color in (
            ('参考动作',BASE,'ref','#888888'),('原 0.125',BASE,'state','#183e70'),
            ('零权重',out/'development'/f"w0-{selection['update']}",'state','#d3993d'),
            ('高频权重 0.30',out/'five','state','#b43751')):
        with np.load(d/f'{case}.npz') as data:
            s=trace(data[key][:,:29],data['ref'],model)
        fast=sosfiltfilt(butter(4,4,fs=50,btype='highpass',output='sos'),s,axis=0)
        for row in range(2):
            ax=axes[row,col]
            ax.plot(np.arange(50,126)*.02,fast[50:126,row],label=label,color=color,lw=1.4,
                    ls='--' if label=='原 0.125' else '-')
            ax.grid(axis='y',alpha=.15)
            ax.spines[['top','right']].set_visible(False)
axes[0,0].set_ylabel('头部侧倾（度）')
axes[1,0].set_ylabel('两肩高度差（厘米）')
for ax in axes[1]:
    ax.set_xlabel('回放时间（秒）')
fig.suptitle('4 Hz 以上的肩头波动',y=.98)
handles,labels=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False)
fig.tight_layout(rect=[0,.07,1,.95])
fig.savefig(out/'肩头快抖.png',dpi=150)

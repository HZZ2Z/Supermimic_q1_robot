"""Compare high-frequency motion within the same touchdown-relative time windows."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
import numpy as np
out=Path(__file__).resolve().parents[2]/'outputs/landing-response-1205'
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':'Noto Sans CJK JP','axes.unicode_minus':False})
paired=json.loads((out/'paired-landings.json').read_text())
fig,axes=plt.subplots(2,3,figsize=(11,5.4),sharex=True,sharey=True)
for row,(route,records) in enumerate(paired.items()):
    original=np.load(out/f'{route}-aligned.npz')['head_hp']
    current=np.load(out/f'{route}-candidate-aligned.npz')['highpass'][:,0]
    for col,e in enumerate(records):
        ax=axes[row,col]
        off=np.arange(-70,161)
        for sig,t,color,label in ((original,e['parent_land'],'#455d78','原 0.125'),(current,e['candidate_land'],'#ad4542','髋侧摆预览平滑')):
            ax.plot(off*2,sig[int(round(t/.002))+off],color=color,label=label,lw=1.5)
        ax.axvline(0,color='#1d2532',ls='--',lw=1)
        ax.grid(axis='y',alpha=.18);ax.spines[['right','top']].set_visible(False)
        ax.set_title(('直行' if route=='straight' else '绕杆')+f' · 原版落地 {e["parent_land"]:.3f} s',loc='left',fontsize=10)
        if col==0:ax.set_ylabel('头部侧倾快抖（°）')
        if row==1:ax.set_xlabel('距各自左脚落地时间（ms）')
axes[0,0].legend(frameon=False,fontsize=8)
fig.suptitle('同一步换重的头部波动（4 Hz 以上）')
fig.tight_layout()
fig.savefig(out/'落脚前后对照.png',dpi=145)

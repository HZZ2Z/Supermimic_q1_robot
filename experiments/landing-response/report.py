"""Write the local experiment note after the acceptance audit."""
from pathlib import Path
import json
from statistics import mean
p=Path(__file__).resolve().parents[2]/'outputs/landing-response-1205'
r=json.loads((p/'results.json').read_text())
e=json.loads((p/'events.json').read_text())
m=r['motion'];b,c=r['comparison']['parent'],r['comparison']['candidate']
lines=['# 0.125 版着地诊断与髋侧摆对照','',
'在原课程 MuJoCo 环境中逐条重放保存的原版动作。所有 20 ms 控制步的状态均与原版逐元素相同。每个控制步记录 10 个物理子步，累加同侧脚底与地面接触点的法向力。落地定义为至少 60 ms 低于 10 N 后连续 4 个子步达到 10 N。头部侧倾与两肩高度差按同一时刻的运动学读数计算，4 Hz 以上分量用四阶零相位高通离线提取。每条路线去除首尾 0.5 秒，按头部快抖峰值选三个相互分离、对应不同落地的片段。','',
'| 路线 | 左脚落地 s | 头部峰距落地 ms | 头部快抖峰 ° | 肩高差快抖 cm | 前 80 ms 左脚力峰 N | 落地附近最大腿指令快变 |',
'|---|---:|---:|---:|---:|---:|---|']
for rt in e:
    for x in rt['records']:
        lines.append(f"| {rt['case']} | {x['t_land']:.3f} | {x['lag_ms']:+d} | {x['head_deg']:+.2f} | {x['shoulder_cm']:+.2f} | {x['intervention']['same']['peak_load_N']:.0f} | {x['cmd_joint']} {x['cmd_deg']:+.1f}°，{x['cmd_lag_ms']:+d} ms |")
lines+=['','同状态短时分支保留原始控制轨迹作为对照。在另一分支中仅把地面接触时间常数加倍；在指令分支中保持原地面，渐入替换指定腿关节的高频成分，其余指令逐帧相同。前者改变本地地面接触，后者使用未来样本构造离线平滑对照。实际策略只能读取公开观测与课程参考预览。以原头部峰前后各 40 ms 的 RMS 计算每步相对变化并等权平均：','']
events=[x for rt in e for x in rt['records']]
for name,label in [('soft_contact','地面接触调软'),('smooth_command','全部腿部指令平滑'),('hip_roll','只平滑两个髋侧摆指令'),('ankle_roll','只平滑踝侧摆'),('knees','只平滑膝')]:
    change=100*(mean(x['intervention'][name]['peak_window_rms']/x['intervention']['same']['peak_window_rms'] for x in events)-1)
    force=100*(mean(x['intervention'][name]['peak_load_N']/x['intervention']['same']['peak_load_N'] for x in events)-1)
    lines.append(f'- {label}：头部波动 {change:+.1f}%，着地力峰 {force:+.1f}%。')
lines+=['','六个样本有意选自极端换重，接触仍参与传力。这些幅度是不同短时干预的灵敏度，不是对所有步态的因果贡献百分比。','',
'[直行力与指令对齐](straight-对齐.png) · [绕杆力与指令对齐](nominal-01-对齐.png) · [新旧策略同一步对照](落脚前后对照.png)','',
'## 单项策略修改','',
'保留原版全部网络权重与 0.125 腰部反馈，仅在最后两个髋侧摆目标上混合预览预测结果。预测器使用原版自身在四条开发路线的 28 条仿真轨迹，用平滑后的自训策略髋目标作监督；24 条拟合、4 条按起点种子留出。输入仅使用本时刻公开历史和参考预览。学习阶段未引入教师模型、接触力输入或额外奖励。最终权重的混合系数为 0.45，未使用额外骨盆反向补偿。原策略保留在原目录。','',
'| 指标 | 原版 | 候选 |','|---|---:|---:|']
for case,title in [('straight','直行'),('nominal-01','标准绕杆')]:
    for ix,measure,unit in [(0,'头部快抖','° RMS'),(1,'肩高差快抖','cm RMS')]:
        lines.append(f"| {title}{measure}（{unit}） | {m['parent'][case]['highpass4_rms'][ix]:.3f} | {m['candidate'][case]['highpass4_rms'][ix]:.3f} |")
    lines.append(f"| {title}躯干整体侧倾摆幅（°，P95−P5） | {m['parent'][case]['roll_deg']:.2f} | {m['candidate'][case]['roll_deg']:.2f} |")
lines += [f"| 五场承重脚滑移均速（cm/s） | {100*b['mean_loaded_slip']:.2f} | {100*c['mean_loaded_slip']:.2f} |",
          f"| 五场承重滑移超速时间占比 | {100*b['mean_slip_fraction']:.2f}% | {100*c['mean_slip_fraction']:.2f}% |",
          f"| 左转步数 | {b['left_steps']}/298 | {c['left_steps']}/298 |",
          f"| 课程起点 | 40/40 | {r['official']['successes']}/40 |",
          f"| 独立起点 | 24/24 | {r['independent']['candidate']}/24 |"]
for case,v in r['fresh'].items():
    lines.append(f"| 全新扰动 {case} | {v['parent']}/{v['n']} | {v['candidate']}/{v['n']} |")
lines+=['',f"候选通过全部既有门槛：{r['acceptance']}。完整数字、配对起点和具体得失见 [验收结果](results.json)。",'',
'[候选权重](candidate.pt) · [原版](../../logs/q1-pole-weaving-scratch/posture-cal125/best.pt) · [直行回放](finalists/reserve-045/straight.mp4) · [标准绕杆回放](finalists/reserve-045/nominal-01.mp4) · [左转回放](finalists/reserve-045/left_turn.mp4)','',
'在 V1 根目录运行交互回放。','','```bash','source experiments/contralateral-arm/env.sh','/home/wangzihe/miniconda3/envs/env_q1/bin/python -m pole_task.play --checkpoint outputs/landing-response-1205/candidate.pt --case nominal-01 --device cpu --gui','```']
(p/'README.md').write_text('\n'.join(lines)+'\n')

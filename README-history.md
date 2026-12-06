# SuperMimic Q1 三杆绕行 · 1204 无 warmup

本分支发布 **B 组第 900 次更新**的学生策略。模型从随机参数开始，用四段训练参考和机器人动力学生成动作标签，再通过 PPO 学习绕杆。训练沿用小组自己得到的检查点。课程提供的演示模型及 warmup 权重未参与初始化、微调或训练数据生成。

B-900 在课程评估器的 **40 个扰动起点全部通过，15/15**，五个本地固定场景也全部通过。A-700 同样获得课程满分。B-900 的左转跟踪更准，A-700 的平均足底滑移更低。[推荐权重](checkpoints/1204-B/best.pt) · [A 组权重](checkpoints/1204-A/best.pt) · [评估汇总](docs/versions/1204-nowarmup/summary.json)

## 版本演示

<table>
<tr><th>B2400 · 历史对照</th><th>A-700 · 位置权重 1.00</th><th>B-900 · 位置权重 1.25</th></tr>
<tr>
<td><a href="docs/assets/demos/V1-B2400-nominal-01.mp4"><img src="docs/assets/demos/V1-B2400-nominal-01.gif" width="300" alt="B2400 标准绕杆回放"></a></td>
<td><a href="docs/assets/demos/1204-a700.mp4"><img src="docs/assets/demos/1204-a700.gif" width="300" alt="A-700 标准绕杆回放"></a></td>
<td><a href="docs/assets/demos/1204-b900.mp4"><img src="docs/assets/demos/1204-b900.gif" width="300" alt="B-900 标准绕杆回放"></a></td>
</tr>
</table>

### 参考动作与学生策略

[![从左至右为训练参考、A-700、B-900，同一帧、同一相机](docs/assets/demos/1204-nowarmup.gif)](docs/assets/demos/1204-nowarmup.mp4)

点击动图可看完整 MP4。三栏对应同一个标准起点，从第 0 帧同步播放，覆盖 675 个控制步、13.5 秒仿真时间。

## 课程统一测评

两组均从自训 PPO-05 开始，进行 1,000 次更新。按四场开发验收和八个扰动起点选择检查点，然后冻结权重。另取 16 个新起点，PPO-05 通过 13 个，A、B 均通过 16 个。下表来自课程 v3 的 40 个固定种子，起点位置偏移最多 5 cm，朝向偏移最多 5°。

| 模型 | 通过回合 | 得分 / 15 | 摔倒 / 碰杆 | 平均轨迹 RMSE | 平均终点误差 |
|---|---:|---:|---:|---:|---:|
| B2400 | 40/40 | 15.00 | 0 / 0 | 1.71 cm | 1.43 cm |
| PPO-05 | 30/40 | 11.54 | 10 / 0 | 2.84 cm | 124.95 cm |
| A-700 | 40/40 | 15.00 | 0 / 0 | 1.36 cm | 0.55 cm |
| **B-900** | **40/40** | **15.00** | **0 / 0** | **1.34 cm** | **0.25 cm** |

[A 组逐回合结果](docs/versions/1204-nowarmup/a-course.csv) · [B 组逐回合结果](docs/versions/1204-nowarmup/b-course.csv) · [16 起点配对结果](docs/versions/1204-nowarmup/paired-16.json) · [评分器版本及文件哈希](docs/versions/1204-nowarmup/evaluator.json)

## 五场效果对比

标准绕杆、留出绕杆、直行、左转、右转均从第 0 帧开始。综合误差对轨迹 RMSE、承重滑移均速和超速时间比例分别归一化，再按场景平均，数值越低越好。表中的均值对五场等权。

| 模型 | 通过 | 综合误差 | 平均轨迹 RMSE | 平均承重滑移均速 | 平均滑移超速比例 |
|---|---:|---:|---:|---:|---:|
| B2400 | 5/5 | 1.536 | 1.77 cm | 0.0784 m/s | 14.04% |
| PPO-05 | 5/5 | **0.927** | 1.78 cm | **0.0369 m/s** | **10.14%** |
| A-700 | 5/5 | 1.026 | 2.44 cm | 0.0407 m/s | 10.90% |
| B-900 | 5/5 | 1.059 | **1.57 cm** | 0.0435 m/s | 11.55% |

提高位置权重后，左转 RMSE 从 6.17 cm 降至 1.58 cm。两组在这批起点的成功率持平，每组各训练一次。结果来自 MuJoCo 仿真。[A 组五场报告](docs/versions/1204-nowarmup/a-five.json) · [B 组五场报告](docs/versions/1204-nowarmup/b-five.json)

## 快速启动与回放

在本分支仓库根目录运行。权重随分支提供。已有项目环境时，可从激活环境开始。

```bash
conda env create -f environment.yml
conda activate env_q1
export PYTHONPATH="$PWD/courses/pole-weaving:$PWD/shared/supermimic:$PWD/shared/q1-mujoco:$PWD/3rdparty/SuperMimic/src"
sha256sum -c checkpoints/1204-SHA256SUMS

python -m pole_task.play --checkpoint checkpoints/1204-B/best.pt \
  --case nominal-01 --device cpu --seed 20261103 --loops 1 --gui
python -m pole_task.evaluate --checkpoint checkpoints/1204-B/best.pt \
  --device cpu --seed 20261103 --output outputs/1204-B/five.json
python -m course_evaluation --task pole-weaving --checkpoint checkpoints/1204-B/best.pt \
  --device cpu --episodes 40 --output outputs/1204-B/course.json
```

无图形桌面时去掉 `--gui`。历史 B2400 的训练说明和展示见 [main 分支](https://github.com/HZZ2Z/Supermimic_q1_robot/tree/main)。

## 训练主线与学生策略接口

默认入口使用[发布版 B 组配置](courses/pole-weaving/pole_task/config-b900.json)，从随仓库提供的小组自训 PPO-05 权重开始，只训练 B 组。位置跟踪权重为 1.25，计划更新 1,000 次；B-900 是原实验按开发起点选出的第 900 次检查点。新运行将自己的 best.pt 和 latest.pt 写入 logs/q1-pole-weaving-scratch/b900-日期-时间/。

```bash
python -m q1_supermimic.train --check
python -m q1_supermimic.train
```

[训练数据、训练阶段和复跑命令](docs/versions/1204-nowarmup/training.md) · [接入课程自定义策略评估器](docs/versions/1204-nowarmup/training.md#课程自定义策略入口) · [上游课程项目](https://github.com/MohismLab/master_project_q1_robot_soccer)

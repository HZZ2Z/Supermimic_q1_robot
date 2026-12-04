# 1204 无 warmup 训练记录

发布模型沿用小组自训权重，完整路径为随机初始化学生 C4 → PPO-01 → PPO-02 → PPO-03 → PPO-04 → PPO-05 → A-700 / B-900。A 和 B 独立从 PPO-05 的同一份权重开始。学生用网络预测 12 个腿部控制量，上身关节跟随可见参考动作，推理输入为公开的 10 × 78 历史观测和 570 维目标。[PPO-05 的祖先权重记录](ppo-05-lineage.json) · [发布权重校验和](../../../checkpoints/1204-SHA256SUMS)

## 默认训练入口

在仓库根目录运行 `python -m q1_supermimic.train --check` 验证自训父权重、训练场景和 CUDA。运行 `python -m q1_supermimic.train` 启动 B 组；底层入口 `python -m pole_task.training` 使用同一[配置](../../../courses/pole-weaving/pole_task/config-b900.json)。该阶段从 PPO-05 训练新一轮 1,000 次更新。权重文件只保存 actor；完整训练链和随机初始化的基础策略见下文。

## 复跑最后一轮 A/B

从仓库根目录激活 README 中的环境。脚本读取随分支提供的 PPO-05，依次跑 A、B，每组 1,000 次更新，最后用另外 16 个相同起点比较三份权重。标准输出、配置、开发评估与检查点保存在 logs/q1-pole-weaving-scratch 下。

```bash
bash experiments/scratch-physics/run-start-tracking-ab.sh
```

两组共用随机种子 3102027、96 个并行训练环境和 32 步采样长度。前 200 次更新逐步将重置扰动加到 5 cm、5°。A 的根部 XYZ 位置奖励系数为 1.00，B 为 1.25；两组的足底滑移、摔倒惩罚和其他跟踪项均相同。四个开发场景的验收结果优先，其次比较八个固定开发起点的完成数、存活步数及场景指标。最终选中 A 第 700 次和 B 第 900 次。

## 从随机参数训练基础策略

分支保存了当时使用的四批自生成控制标签。每批的 report.json 记录参考与样本哈希、采样起点和物理回放结果，generator.py 是该批生成时的快照。训练只使用标准绕杆、直行、左转和右转参考，留出路线 eval-01 用于最终五场评估。物理优化器只在制作标签时使用训练参考和机器人动力学。学生训练器在加载时验证数据来源和哈希。

```bash
data=experiments/scratch-physics/data
python experiments/scratch-physics/train_actor.py \
  --dataset "$data/v1" --dataset "$data/v2" --dataset "$data/v3" --dataset "$data/v4" \
  --select-source-per-case --tracking-residual --standardize --startup-sampling \
  --updates 6000 --eval-interval 500 --output logs/retrain-c4
```

接下来的 PPO 阶段都从上一阶段的开发集最佳模型继续训练，保留每阶段的输出目录和 config.json。下表是归档实验的更新数和选中次数；不同平台重新训练可能选择不同检查点。PPO-05 的入选权重和配置随分支提供，可以直接独立复跑最后一轮 A/B。

| 阶段 | 更新数 | 归档选中更新 | 环境数 | Actor 学习率 | 探索标准差 |
|---|---:|---:|---:|---:|---:|
| C4 | 6000 | 6000 | 离线标签 | 0.0003 | — |
| PPO-01 | 300 | 280 | 64 | 0.00004 | exp(−1.7) |
| PPO-02 | 1000 | 750 | 64 | 0.00007 | 0.14 |
| PPO-03 | 1000 | 1000 | 96 | 0.00006 | 0.15 |
| PPO-04 | 1500 | 1200 | 96 | 0.00005 | 0.12 |
| PPO-05 | 1000 | 350 | 96 | 0.000035 | 0.10 |

PPO-02 开始每阶段先单独训练价值网络 30 次。PPO-03 起标准路线采样占比为 0.5，摔倒惩罚为 10；PPO-03 至 PPO-05 的滑移超速权重依次为 0.25、0.35、0.55。PPO-05 引入按接触力加权的足底速度。后续阶段每 50 次检查开发场景，PPO-01 每 20 次检查。[标签生成](../../../experiments/scratch-physics/make_labels.py) · [学生训练](../../../experiments/scratch-physics/train_actor.py) · [PPO 训练](../../../experiments/scratch-physics/ppo.py)

## 课程自定义策略入口

正式报告使用老师仓库提交 2fe66a5867559ad4799e2fab62c4d0431354c37a 和对应的 SuperMimic 子模块。课程评估器与学生仓库可以放在两个目录。先在学生仓库设置下列变量，再切到已经安装好依赖、子模块和任务资产的课程评估器根目录运行。适配器通过独立进程加载学生模型，每步传递公开的 history 和 goal，返回 22 维动作。

```bash
student_repo="$PWD"
cd /path/to/master_project_q1_robot_soccer
PYTHONPATH="shared/supermimic:courses/pole-weaving:shared/q1-mujoco:$student_repo/experiments/scratch-physics" \
  python -m course_evaluation --task pole-weaving --policy course_policy:load \
    --checkpoint "$student_repo/checkpoints/1204-B/best.pt" --device cpu --episodes 40 \
    --output "$student_repo/outputs/1204-B/course-official.json"
```

[官方版本与源码哈希](evaluator.json) · [B-900 的原始 40 回合报告](b-course.json)

# SuperMimic 人形机器人三杆绕行实验

在 MuJoCo 中训练 Q1 人形机器人跟随参考动作，完成三杆 S 形绕行。训练结合仿真采样和世界模型想象，评估时记录路线完成情况、轨迹误差和足底滑移。足球场只提供仿真场景。

作业最终版是 `main` 上的 B2400，对应 B 组第 2400 次更新的 `best.pt`。用固定种子在 CPU 上复评，五个场景全部通过。

[版本演示](#版本演示) · [姿态追踪对照](#参考动作与-b2400) · [效果对比](#效果对比) · [课程测评](#课程统一测评) · [环境配置](#快速启动) · [回放与评估](#回放和评估发布权重) · [重新训练](#从-warmup-复现-b2400)

项目基于 [MohismLab 的 Q1 Robot Soccer](https://github.com/MohismLab/master_project_q1_robot_soccer)。

## 版本演示

<table>
  <tr>
    <th width="33%">Baseline</th>
    <th width="33%">Foot slip 2100</th>
    <th width="33%">B2400</th>
  </tr>
  <tr>
    <td><a href="docs/assets/demos/baseline-nominal-01.mp4"><img src="docs/assets/demos/baseline-nominal-01.gif" width="300" alt="Baseline 完成一次 nominal-01 绕杆"></a></td>
    <td><a href="docs/assets/demos/reward-footflip-20261115-2100.mp4"><img src="docs/assets/demos/reward-footflip-20261115-2100.gif" width="300" alt="Foot slip 第 2100 次检查点回放"></a></td>
    <td><a href="docs/assets/demos/V1-B2400-nominal-01.mp4"><img src="docs/assets/demos/V1-B2400-nominal-01.gif" width="300" alt="B2400 完整 CPU 绕杆回放"></a></td>
  </tr>
</table>

点击图片打开 MP4。B2400 演示覆盖 `nominal-01` 的 675 个控制步，仿真时间为 13.5 秒。

### 参考动作与 B2400

左侧按原始参考轨迹回放 Q1 的位置和关节姿态，右侧是 B2400 在 MuJoCo 中的 CPU 策略回放。两侧使用同一个跟随相机，按 `nominal-01` 的控制帧对齐。转弯时可以对照躯干朝向、摆臂和落脚姿态。

[![左侧参考动作，右侧 B2400 策略，按控制帧同步](docs/assets/demos/B2400-reference-comparison-nominal-01.gif)](docs/assets/demos/B2400-reference-comparison-nominal-01.mp4)

动图截取中段转弯。 [观看完整对照 MP4（50 FPS，13.5 秒）](docs/assets/demos/B2400-reference-comparison-nominal-01.mp4)

## 效果对比

三个版本均用 CPU、相同的参考动作和起始种子 `20261103`。前三项是主路线 `nominal-01` 的结果。

| 指标 | Baseline | Foot slip 2100 | B2400 |
|---|---:|---:|---:|
| 全接触滑移均速（m/s） | 0.1727 | 0.0910 | 0.0833 |
| 超速承重时间比例 | 30.48% | 16.83% | 13.58% |
| 根部 XY 轨迹 RMSE（cm） | 2.73 | 2.69 | 1.65 |
| 五场景通过数 | 0/5 | 4/5 | 5/5 |

Baseline 按后来加入的滑移门槛复评。足底滑移速度超过 0.05 m/s 的承重时间计入超速比例。验收检查路线和接触指标，滑移均速上限为 0.10 m/s，超速比例上限为 20%。

与 Foot slip 2100 相比，B2400 左转的连续承重滑移均速下降 36.9%，再承重滑移积分下降 54.0%。左转和直行的总承重时间约少 7%。与 B2200 相比，B2400 的直行再承重滑移积分增加 13.6%。

这些数据来自固定种子的仿真。实机、随机扰动和多种子训练仍需独立测试，指标变化也无法归因于单一奖励或采样改动。 [五场景原始数据](docs/versions/V1-evaluation.json) · [历史对照](docs/versions/reward_footflip.json) · [实验记录](docs/versions/V1.md)

## 课程统一测评

B2400 使用老师的绕杆测评 v3 在 CPU 上完成 40 回合。每回合使用 `nominal-01`，种子从 `20261103` 到 `20261142`。起点位置偏移最多 5 cm、朝向偏移最多 5°，课程分数按 `10 × 成功率 + 5 × 平均进度` 计算。 [上游测评规范](https://github.com/MohismLab/master_project_q1_robot_soccer/blob/a16664cc2ff785dac42943b9ce3b55958f51cd3d/openspec/changes/unify-course-evaluation/specs/course-evaluation/spec.md)

| 指标 | B2400 |
|---|---:|
| 成功率 | 40/40（100.0%） |
| Wilson 95% 置信区间 | 91.2% 到 100.0% |
| 平均进度 | 1.00 / 1.00 |
| 课程自评得分 | 15.00 / 15 |
| 平均正确通过杆数 | 3.00 / 3 |
| 碰杆 / 摔倒 | 0 / 0 |
| 成功回合平均完成时间 | 13.5 s（40 回合） |
| 平均终点误差 | 1.43 cm |
| 平均根部 XY 轨迹 RMSE | 1.71 cm |

用老师仓库的原版入口复核了全部 40 回合。移植版的逐回合测评数据和汇总与原版一致。课程自评采用扰动起点，前面的 5/5 来自固定五场景和本项目的滑移验收。 [完整 JSON](docs/versions/B2400-course-v3.json) · [逐回合 CSV](docs/versions/B2400-course-v3.csv)

按下方环境说明和权重校验步骤准备好仓库，从根目录运行：

```bash
python -m course_evaluation --task pole-weaving \
  --checkpoint checkpoints/V1-best.pt --device cpu \
  --output outputs/B2400-course-v3/evaluation.json
```

终端会显示中文进度和结果摘要，JSON 和 CSV 写在同一目录。默认运行 40 回合用于正式自评，`--episodes 3` 可先检查命令。

## 快速启动

在 Linux 的 Bash 终端中运行，先安装 Git 和 Conda。回放和评估可以用 CPU。重新训练需要能运行 PyTorch CUDA 12.8 构建的 NVIDIA GPU，训练前至少留出 4 GiB 显存。

```bash
git clone --branch main --single-branch \
  https://github.com/HZZ2Z/Supermimic_q1_robot.git
cd Supermimic_q1_robot

conda env create -f environment.yml
conda activate env_q1
export PYTHONPATH="$PWD/courses/pole-weaving:$PWD/shared/supermimic:$PWD/shared/q1-mujoco:$PWD/3rdparty/SuperMimic/src"
```

已有匹配的 `env_q1` 时可以跳过环境创建。后续命令都从仓库根目录执行。打开新终端时，重新激活环境并设置 `PYTHONPATH`。 [依赖清单](requirements.txt) · [环境指南](docs/setup.md)

```bash
git rev-parse HEAD
python - <<'PY'
import sys
import mujoco
import numpy
import pole_task
import torch

print("Python", sys.version.split()[0])
print("PyTorch", torch.__version__)
print("MuJoCo", mujoco.__version__)
print("NumPy", numpy.__version__)
print("pole_task", pole_task.__file__)
print("CUDA available", torch.cuda.is_available())
PY
```

复训环境使用 Python 3.11.18、PyTorch `2.9.0+cu128`、MuJoCo `3.17.0` 和 NumPy `2.4.6`，GPU 为 RTX 5070 Ti Laptop。`pole_task` 的路径应指向刚克隆的仓库。若 CUDA 为 `False`，仍可继续做下面的 CPU 回放和评估。

## 回放和评估发布权重

下载 B2400 的 `best.pt`，把命令中的 `/path/to/V1/best.pt` 换成实际文件路径。哈希校验通过后，命令会回放一次主路线并写出 JSON。通过时，`route_completed` 为 `true`，`fall` 和 `pole_collision` 均为 `false`。 [下载 B2400 权重](https://drive.google.com/drive/folders/1lB6t3sj8tbau3Vs45u11exjp2ng0hnG-?usp=drive_link)

```bash
mkdir -p checkpoints
cp /path/to/V1/best.pt checkpoints/V1-best.pt
sha256sum --check <<'SHA256' &&
575cc1fd81cf56f1258e61b4e7b2bddc05681922541146a7051a13442b042c05  checkpoints/V1-best.pt
SHA256
python -m pole_task.play --checkpoint checkpoints/V1-best.pt \
  --case nominal-01 --device cpu --seed 20261103 --loops 1 \
  --output outputs/V1-playback/nominal-01.json
```

有图形桌面时，可以给回放命令加 `--gui`。自动评估使用同一个模型，依次运行 `nominal-01`、`eval-01`、`straight`、`left_turn` 和 `right_turn`。

```bash
python -m pole_task.evaluate --checkpoint checkpoints/V1-best.pt \
  --device cpu --seed 20261103 --output outputs/V1-evaluation/evaluation.json

python - <<'PY'
import json
from pathlib import Path

report = json.loads(Path("outputs/V1-evaluation/evaluation.json").read_text())
cases = report["cases"]
print(f'{sum(case["success"] for case in cases.values())}/{len(cases)}')
for name, case in cases.items():
    print(name, case["success"],
          f'RMSE={case["root_xy_rmse_m"] * 100:.2f} cm',
          f'slip={case["foot_slip_mean_m_s"]:.5f} m/s')
PY
```

预期五场景为 `5/5`。若校验或指标有差异，先记录实际的 Git 提交、依赖版本和评估 JSON。 [换电脑后的排查步骤](docs/versions/B2400-reproduction.md#换电脑后结果对不上怎么查)

## 从 warmup 复现 B2400

训练使用源任务 7.7 的 `checkpoint_2000.pt` 初始化。把下载路径换成实际位置，按原哈希同时校验 warmup 和 `B.json`。训练中第 1 到 2000 次更新冻结 Actor，随后开启 Actor 更新和物理随机化。 [下载 warmup 权重](https://drive.google.com/file/d/1PmM1NoD09gKIwzqlj3-rCeQRdffVutjJ/view?usp=sharing) · [原始配置](experiments/reward-sampling/B.json)

```bash
b2400_config=experiments/reward-sampling/B.json
b2400_warmup=courses/pole-weaving/pole_task/assets/checkpoints/warmup-checkpoint_2000.pt
b2400_runs=logs/q1-pole-weaving/experiment-B

mkdir -p "$(dirname "$b2400_warmup")"
cp /path/to/checkpoint_2000.pt "$b2400_warmup"
sha256sum --check <<CHECKSUMS &&
4229ee3b9d58627dbcd8551651abc8f92d67e9a4e698a4105895c9c6bf6596ea  $b2400_config
b27dabb8c1f1698b669f7dcb59b5b08f1655a7a43f85b57b2686f76096a224f5  $b2400_warmup
CHECKSUMS
python -m pole_task.preflight --config "$b2400_config"
```

确认 `training_ready`、`initialization.strictly_loaded` 和 `hardware.ready` 都为 `true`。按下面三个代码块逐段运行。每段的 `stop_reason.json` 应显示 `reason: caller_update_limit`，`update` 应到达该段的上限。同名目录已存在时，训练入口会停止，重复实验请使用独立的仓库副本。

在 1000 和 2200 次更新后恢复会重设随机种子并重新采集 replay。这两次恢复属于原实验流程。若系统没有可用的 systemd 用户会话，可以在当前终端直接执行各段的 `python` 命令，保留其全部参数。

```bash
# 源 warmup 到第 1000 次更新
systemd-run --user --scope --unit=q1-b2400-repro-warmup \
  python -u -m pole_task.training --config "$b2400_config" \
  --max-updates 1000 --run-name B-stratified-to1000 &&
cat "$b2400_runs/B-stratified-to1000/stop_reason.json"
```

```bash
# 从本轮的 1000 恢复，到第 2200 次更新
systemd-run --user --scope --unit=q1-b2400-repro-resume \
  python -u -m pole_task.training --config "$b2400_config" \
  --resume-checkpoint "$b2400_runs/B-stratified-to1000/latest.pt" \
  --max-updates 2200 --run-name B-stratified-from1000-to2200 &&
cat "$b2400_runs/B-stratified-from1000-to2200/stop_reason.json"
```

```bash
# 从本轮的 2200 恢复，到第 2500 次更新
systemd-run --user --scope --unit=q1-b2400-repro-to2500 \
  python -u -m pole_task.training --config "$b2400_config" \
  --resume-checkpoint "$b2400_runs/B-stratified-from1000-to2200/checkpoint-002200.pt" \
  --max-updates 2500 --run-name B2200_2500 &&
cat "$b2400_runs/B2200_2500/stop_reason.json"
```

结束后检查 `best.pt` 记录的更新轮次，再用本轮的第 2400 次检查点复评。第 2500 次的 `latest.pt` 在原实验的 CPU 复评中通过 2/5 场景。

```bash
b2400_final="$b2400_runs/B2200_2500"
python -c 'import sys, torch; print(torch.load(sys.argv[1], map_location="cpu", weights_only=True)["update"])' \
  "$b2400_final/best.pt"
python -m pole_task.evaluate --checkpoint "$b2400_final/checkpoint-002400.pt" \
  --device cpu --seed 20261103 --output outputs/B2400-reproduction/evaluation.json
```

已核验的复训再次选中第 2400 次，三段采样与训练日志逐字节一致。第 2400 次的模型张量和优化器状态逐位一致，五场景 CPU 指标也逐项一致。 [固定提交、训练参数和验收记录](docs/versions/B2400-reproduction.md) · [原始训练日志](logs/README.md)

## 历史版本

| 版本 | 改动 | 记录 |
|---|---|---|
| Baseline | 原始模仿和路线跟踪 | [上游仓库](https://github.com/MohismLab/master_project_q1_robot_soccer) |
| Foot slip 2100 | 修复摩擦随机化，加入滑移和落脚速度惩罚 | [历史分支](https://github.com/HZZ2Z/Supermimic_q1_robot/tree/reward_footflip) |
| B2400 | Actor 起点四段轮换，保留最近两批 replay，修复恢复边界和 patience 计数 | [历史 V1 分支](https://github.com/HZZ2Z/Supermimic_q1_robot/tree/V1) · [检查点身份](docs/versions/V1.json) |

[训练源码](courses/pole-weaving) · [演示来源](docs/versions/demos.json) · [许可证](LICENSE)

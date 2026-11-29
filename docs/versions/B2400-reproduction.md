# B2400 完整复现配方

从源任务 7.7 的登记 warmup 开始，按 **0 → 1000 → 2200 → 2500** 分三次运行。在 1000 和 2200 两次恢复时，训练入口会重设随机种子并重新采集 replay。保留这两次恢复，第三段跑到 2500，由原验收规则选出第 **2400** 次更新。

## 源码、环境与初始权重

在独立的 Linux 工作目录使用下方固定的 V1 提交。这个版本包含训练代码、机器人资产和参考轨迹。已验证的复训使用 Python 3.11.18、PyTorch 2.9.0+cu128、MuJoCo 3.17.0、NumPy 2.4.6 和 RTX 5070 Ti Laptop GPU（`cuda:0`）。其余依赖以该提交的 `requirements.txt` 为准。

```bash
git clone --branch V1 --single-branch \
  https://github.com/HZZ2Z/Supermimic_q1_robot.git Supermimic_q1_robot-B2400
cd Supermimic_q1_robot-B2400
git checkout --detach e51367d3e53d7b3f2503eda6f629e291a2ffbc9f

# 已有匹配的 env_q1 时，跳过创建环境。
conda env create -f environment.yml
conda activate env_q1
export PYTHONPATH="$PWD/courses/pole-weaving:$PWD/shared/supermimic:$PWD/shared/q1-mujoco:$PWD/3rdparty/SuperMimic/src"

# 恢复原实验当时的默认配置，供最后的 CPU 评估入口读取。
cp experiments/reward-sampling/pre-V1-main.json courses/pole-weaving/pole_task/config.json
```

向项目维护者获取源任务 7.7 的 `checkpoint_2000.pt`，把示例源路径换成实际文件位置。训练的 B 配置和 warmup 文件都按原 SHA-256 校验。源任务的第 2000 次检查点用于初始化，随后本实验还会执行 2000 次冻结 Actor 的更新。 [资产说明](https://github.com/HZZ2Z/Supermimic_q1_robot/blob/e51367d3e53d7b3f2503eda6f629e291a2ffbc9f/docs/pole-weaving.md#所需资产)

```bash
b2400_config=experiments/reward-sampling/B.json
b2400_warmup=courses/pole-weaving/pole_task/assets/checkpoints/warmup-checkpoint_2000.pt
b2400_runs=logs/q1-pole-weaving/experiment-B

mkdir -p "$(dirname "$b2400_warmup")"
cp /path/to/checkpoint_2000.pt "$b2400_warmup"
sha256sum -c <<CHECKSUMS
4229ee3b9d58627dbcd8551651abc8f92d67e9a4e698a4105895c9c6bf6596ea  $b2400_config
b27dabb8c1f1698b669f7dcb59b5b08f1655a7a43f85b57b2686f76096a224f5  $b2400_warmup
CHECKSUMS
python -m pole_task.preflight --config "$b2400_config"
```

确认两项哈希均通过，且预检查报告中的 `training_ready`、`initialization.strictly_loaded` 和 `hardware.ready` 均为 `true`。原配置要求至少 4 GiB 空闲显存。 [原始 B.json](https://github.com/HZZ2Z/Supermimic_q1_robot/blob/e51367d3e53d7b3f2503eda6f629e291a2ffbc9f/experiments/reward-sampling/B.json)

## 原始训练设置

| 项目 | 生效设置 |
|---|---|
| 随机种子 | `20261103` |
| 第 1–2000 次 | 冻结 Actor，关闭物理随机化，均匀随机起点 |
| 第 2001–2500 次 | 更新 Actor、世界模型和 Critic。开启物理随机化，冻结 Actor 每帧的六个杆位输入对应的权重列 |
| 训练数据 | 每批 `nominal-01` 4 回合，`straight`、`left_turn`、`right_turn` 各 2 回合。`eval-01` 留出供评估 |
| Actor 采样与 replay | `stratified_4` 四段轮换、段内按回合种子随机。每 25 次更新刷新数据，保留最近两批。每次恢复后从新采的一批开始 |
| 优化器与学习率 | Adam。Actor 基础学习率 `1e-5`，betas 为 `(0.9, 0.95)`。世界模型和 Critic 为 `1e-4`，betas 为 `(0.9, 0.999)`。三者的 eps 为 `1e-8`，weight decay 为 0，余弦调度周期 250000 次，最低为基础学习率的 3% |
| 模型与策略批次 | 想象 32 步，模型和策略 batch 各 512，世界模型每次 10 批，Critic 5 epochs × 4 minibatches |
| 奖励与动作 | 足底滑移权重 0.05，近地落脚权重 0.02，手臂关节权重 0.05，动作缩放 0.5 |
| 评估与保存 | 每 25 次评估，训练内评估种子为 `20291103`（训练种子 + 30000）。Actor 阶段每 50 次保存编号快照 |

源任务训练入口以 `B.json` 中的 `source_training` 及已登记的 TOML 为准。每次恢复保留网络、优化器、全局更新编号和选模状态。

## 按原边界执行三段训练

在上面的同一终端逐段执行。每段结束后查看对应目录的 `stop_reason.json`，确认 `reason` 为 `caller_update_limit` 且 `update` 分别为 1000、2200、2500。每段都使用原 B 配置；两个恢复路径都指向本轮前一段生成的文件。

```bash
# 1. 源 warmup → 1000
systemd-run --user --scope --unit=q1-b2400-repro-warmup \
  python -u -m pole_task.training --config "$b2400_config" \
  --max-updates 1000 --run-name B-stratified-to1000
cat "$b2400_runs/B-stratified-to1000/stop_reason.json"
```

```bash
# 2. 1000 → 2200
systemd-run --user --scope --unit=q1-b2400-repro-resume \
  python -u -m pole_task.training --config "$b2400_config" \
  --resume-checkpoint "$b2400_runs/B-stratified-to1000/latest.pt" \
  --max-updates 2200 --run-name B-stratified-from1000-to2200
cat "$b2400_runs/B-stratified-from1000-to2200/stop_reason.json"
```

```bash
# 3. 2200 → 2500
systemd-run --user --scope --unit=q1-b2400-repro-to2500 \
  python -u -m pole_task.training --config "$b2400_config" \
  --resume-checkpoint "$b2400_runs/B-stratified-from1000-to2200/checkpoint-002200.pt" \
  --max-updates 2500 --run-name B2200_2500
cat "$b2400_runs/B2200_2500/stop_reason.json"
```

## 验收与复现记录

训练选模先检查路线和接触门槛。两条绕杆路线要求完成、无摔倒或碰杆，终点误差和轨迹 RMSE 均 ≤ 0.5 m。三个步态保持场景要求无摔倒且轨迹 RMSE ≤ 0.3 m。五场景都要求足底滑移均速 ≤ 0.10 m/s，滑移速度超 0.05 m/s 的承重时间比例 ≤ 20%。在合格模型中，按归一化轨迹 RMSE、滑移均速和超速比例的等权分数选最低者。

检查 `best.pt` 的 `update`，再对固定的编号检查点复评。CPU 复评使用种子 `20261103`。

```bash
b2400_final="$b2400_runs/B2200_2500"
python -c 'import sys, torch; print(torch.load(sys.argv[1], map_location="cpu", weights_only=True)["update"])' \
  "$b2400_final/best.pt"
python -m pole_task.evaluate --checkpoint "$b2400_final/checkpoint-002400.pt" \
  --device cpu --seed 20261103 --output outputs/B2400-reproduction/evaluation.json
```

2026-11-29 的复训中，`best.pt` 再次选中第 2400 次。三段的采样和训练日志与原始 B 实验逐字节一致，分段环境步数分别为 **88,240、112,084、35,387**。在 1000、2200、2400、2500 次保存的 Actor、世界模型和 Critic 张量逐位一致，第 2400 次的优化器状态也一致。`.pt` 文件级哈希随运行路径、启动时间和父检查点哈希等元数据变化。 [原始训练日志](https://github.com/HZZ2Z/Supermimic_q1_robot/tree/e51367d3e53d7b3f2503eda6f629e291a2ffbc9f/logs/q1-pole-weaving)

五场景 CPU 复评 **5/5 通过**，均完成路线、零摔倒、零碰杆，所有评估字段与原版一致。下表数值经过舍入，原始精度见归档。 [原始五场景评估](V1-evaluation.json) · [V1 版本记录](V1.json)

| 场景 | 根部 XY RMSE（cm） | 足底滑移均速（m/s） | 超速承重时间比例 |
|---|---:|---:|---:|
| `nominal-01` | 1.65 | 0.08329 | 13.58% |
| `eval-01` | 1.67 | 0.08033 | 14.12% |
| `straight` | 1.53 | 0.07140 | 14.11% |
| `left_turn` | 1.66 | 0.08647 | 14.64% |
| `right_turn` | 2.33 | 0.07065 | 13.74% |

逐位一致性已在上述环境和训练流程下验证。评估范围为固定种子下的五个仿真场景。

## 换电脑后，结果对不上怎么查

### 先验证发布的 B2400

在另一台电脑完成 [V1 仿真复现环境安装](https://github.com/HZZ2Z/Supermimic_q1_robot/blob/8f4e0d2a5da4897a6ab0bd39071a32387d306658/README.md#reproduce) 后，从 V1 仓库根目录执行。把从 V1 下载入口取得的 B2400 `best.pt` 放在 `checkpoints/V1-best.pt`，或把命令里的路径换成实际位置。公开仓库包含源码、参考轨迹和示例视频，模型权重单独分发。

```bash
git rev-parse HEAD
python -c 'import sys, torch, mujoco, numpy, pole_task; print(sys.version.split()[0], torch.__version__, mujoco.__version__, numpy.__version__); print(pole_task.__file__)'
sha256sum --check <<'SHA256' &&
575cc1fd81cf56f1258e61b4e7b2bddc05681922541146a7051a13442b042c05  checkpoints/V1-best.pt
SHA256
python -m pole_task.evaluate --checkpoint checkpoints/V1-best.pt \
  --device cpu --seed 20261103 --output outputs/B2400-portability/evaluation.json
```

这条哈希专用于原版发布权重。复训生成的 `.pt` 含本机运行元数据，其文件哈希会变化。原实验用相同 CPU 口径比较时，2400 的 `best.pt` 为 **5/5**，2500 的 `latest.pt` 为 **2/5**。如果文件校验通过，再看 JSON 中的五场景结果。若只有 GUI 播放快慢不同，视频显示的是仿真时间，窗口显示速度受机器性能影响。

### 自己训练的结果有差异

先用上面的发布权重做 CPU 对照。若发布权重能达到 5/5，比较你新训练产生的 `checkpoint-002400.pt` 和 `best.pt` 的实际更新号。核对三段的 `identity.json`，确认 B 配置哈希、设备、种子及两个父检查点均与配方一致。再按 1000、2200、2500 的顺序比较各段的 `metrics.jsonl`、`collection.jsonl` 与原始日志，定位差异最早出现在哪段。 [原始训练日志](https://github.com/HZZ2Z/Supermimic_q1_robot/tree/e51367d3e53d7b3f2503eda6f629e291a2ffbc9f/logs/q1-pole-weaving)

即使种子相同，PyTorch 也只在受控范围内提供可复现性。跨 GPU、平台或依赖版本的训练结果需要实测。若核对后仍有差异，记录实际命令、上述版本输出，以及 CPU 评估 JSON 或首个不同阶段的 `identity.json`。 [PyTorch 可复现性说明](https://docs.pytorch.org/docs/2.9/notes/randomness.html)

<div align="center">

<sub>Q1 HUMANOID · MUJOCO · SUPERMIMIC</sub>

# SuperMimic 人形机器人三杆绕行实验

**基于开源项目 https://github.com/MohismLab/master_project_q1_robot_soccer 进行开发**

优化记录与效果展示。

[查看演示](#版本演示) · [比较指标](#效果对比) · [快速启动](#快速启动) · [B2400 复现配方](docs/versions/B2400-reproduction.md) · [实验记录](docs/versions/V1.md) · [下载 B2400 权重](https://drive.google.com/drive/folders/1lB6t3sj8tbau3Vs45u11exjp2ng0hnG-?usp=drive_link)

**作业最终版 · B2400**　｜　**CPU固定五场景验收 5/5**

</div>

---

## 项目介绍

本项目基于 **SuperMimic世界模型框架**，在MuJoCo中训练Q1人形机器人跟随参考动作，完成三杆S形绕行。研究重点是让机器人在跟踪路线的同时，减少足底滑移、改善落脚与支撑切换。

训练结合实际仿真采样与世界模型想象；评估同时检查路线完成、轨迹跟踪、摔倒／碰杆和实际接触滑移。足球场是仿真场景，本任务不训练踢球行为。

| 关注方向 | 如何验证 |
|---|---|
| **跟踪精度** | 根部XY轨迹与同一参考帧对齐，统计坐标RMSE |
| **接触稳定性** | 分开统计触地、离地、连续承重和再承重滑移 |
| **可比较的优化** | 保留baseline和历史模型，统一CPU场景、种子与验收口径 |

> **版本管理**：不同版本按照不同brach保存

## 版本演示

<table>
  <tr>
    <th width="33%">01 · Baseline</th>
    <th width="33%">02 · Foot slip</th>
    <th width="33%">03 · V1</th>
  </tr>
  <tr>
    <td><a href="docs/assets/demos/baseline-nominal-01.mp4"><img src="docs/assets/demos/baseline-nominal-01.gif" width="300" alt="Baseline完成一次nominal-01绕杆"></a></td>
    <td><a href="docs/assets/demos/reward-footflip-20261115-2100.mp4"><img src="docs/assets/demos/reward-footflip-20261115-2100.gif" width="300" alt="Foot slip版本2100检查点完成绕杆"></a></td>
    <td><a href="docs/assets/demos/V1-B2400-nominal-01.mp4"><img src="docs/assets/demos/V1-B2400-nominal-01.gif" width="300" alt="V1的B-2400检查点完整CPU绕杆回放"></a></td>
  </tr>
  <tr>
    <td>原始模仿与路线跟踪</td>
    <td>添加了足底滑移／落脚速度约束</td>
    <td>四段采样与两批replay</td>
  </tr>
</table>

**点击gif查看完整仿真** 

## 效果对比

`nominal-01` · CPU · seed `20261103` · 同一参考动作

| 指标 ↓ | Baseline | Foot slip · 2100 | **V1 · B-2400** |
|---|---:|---:|---:|
| 全接触滑移均速（m/s） | 0.1727 | 0.0910 | **0.0833** |
| 超速承重时间比例 | 30.48% | 16.83% | **13.58%** |
| 路线XY坐标RMSE（cm） | 2.73 | 2.69 | **1.65** |

| 五场景正式验收 ↑ | Baseline | Foot slip · 2100 | **V1 · B-2400** |
|---|---:|---:|---:|
| 通过场景数 | 0/5¹ | 4/5 | **5/5** |

¹ Baseline按后来加入的滑移门槛复评。超速定义为接触滑移速度大于0.05m/s；正式门槛保持滑移均速≤0.10m/s、超速承重比例≤20%，并要求路线正常。

**左转也有改善**：V1相对原2100，连续承重均速下降36.9%、再承重积分下降54.0%。但左转和直行承重时间约少7%，部分接触分项仍有取舍；相对B-2200，直行再承重积分增加13.6%。

[原2100数据](docs/versions/reward_footflip.json) · [V1五场景数据](docs/versions/V1-evaluation.json) · [模型身份与哈希](docs/versions/V1.json)

> 这些结果来自单种子固定仿真。5/5不是实机安全或多种子鲁棒性的证明；各项收益也不能全部归因于单一奖励或采样改动。

## 版本记录

| 版本 | 核心改动 | 分支与检查点 |
|---|---|---|
| **Baseline** | 原始模仿与路线跟踪 | https://github.com/MohismLab/master_project_q1_robot_soccer |
| **Foot slip** | 修复摩擦随机化；加入滑移／近地落脚速度惩罚；接入滑移评估和选模 | branch：`reward_footflip`，2100.pt|
| **V1** | Actor起点四段轮换；保留最近两批replay；完善采样与接触诊断，修复恢复边界和patience计数 | branch:`V1`，B-2400.pt |

作业提交以 `main` 中的 B2400 为准。历史版本名 V1 用于查阅 A/B 实验和归档权重。延长训练的收益与退化、选择第 2400 次的依据，以及复评记录均随当前仓库提供。 [实验说明](docs/versions/V1.md) · [训练日志](logs/README.md)

## 快速启动

### 1 · 获取可运行源码

从 GitHub 克隆 `main` 即可训练、评估和回放。以下命令适用于 Linux / Bash，CPU 可用于评估和回放。

```bash
git clone --branch main --single-branch \
  https://github.com/HZZ2Z/Supermimic_q1_robot.git
cd Supermimic_q1_robot

conda env create -f environment.yml
conda activate env_q1
export PYTHONPATH="$PWD/courses/pole-weaving:$PWD/shared/supermimic:$PWD/shared/q1-mujoco:$PWD/3rdparty/SuperMimic/src"
```

已有匹配的 `env_q1` 可直接激活。 [环境指南](docs/setup.md)

### 2 · 校验 B2400 权重并回放

从[检查点云盘](https://drive.google.com/drive/folders/1lB6t3sj8tbau3Vs45u11exjp2ng0hnG-?usp=drive_link)取得归档的 `best.pt`，把示例路径换成实际下载位置。第 2400 次的 `best.pt` 是报告和演示使用的权重。

```bash
mkdir -p checkpoints
cp /path/to/V1/best.pt checkpoints/V1-best.pt
sha256sum --check <<'SHA256' &&
575cc1fd81cf56f1258e61b4e7b2bddc05681922541146a7051a13442b042c05  checkpoints/V1-best.pt
SHA256
python -m pole_task.play --checkpoint checkpoints/V1-best.pt \
  --case nominal-01 --device cpu --seed 20261103 --loops 1
```

有图形桌面时可添加 `--gui`。回放和评估只需 B2400 权重。从 warmup 训练所需的独立权重见下面第 4 节。

### 3 · 统一CPU评估

```bash
python -m pole_task.evaluate --checkpoint checkpoints/V1-best.pt \
  --device cpu --seed 20261103 --output outputs/V1-evaluation/evaluation.json
```

### 4 · 从源 warmup 复现 B2400

原实验按 `0 → 1000 → 2200 → 2500` 分三段训练，最终选中第 2400 次。复训已核对模型张量、优化器状态和五场景指标，结果与原版一致。 [完整训练配方与验收记录](docs/versions/B2400-reproduction.md) · [换电脑结果对不上？](docs/versions/B2400-reproduction.md#换电脑后结果对不上怎么查)

---

<div align="center">

[训练源码](courses/pole-weaving)　·　[V1 历史分支](https://github.com/HZZ2Z/Supermimic_q1_robot/tree/V1)　·　[历史实现 · Foot slip](https://github.com/HZZ2Z/Supermimic_q1_robot/tree/reward_footflip)　·　[演示来源](docs/versions/demos.json)　·　[许可证](LICENSE)

<sub>保留历史对照，用相同口径验证每一次改进。</sub>

</div>

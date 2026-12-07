# Q1 三杆绕行 · R90

当前绕杆主线采用小组自训的 **R90**。从冻结交付 ZIP 解压到独立目录后，经课程统一评估器复验 **40/40，15/15**，零跌倒、零碰杆。平均水平轨迹误差 2.03 cm，平均终点误差 3.00 cm。两批额外扰动起点各完成 24/24，左转 72/72，右转 48/48。

[查看绕杆交付清单](docs/versions/r90/submission/README.md) · [完整重训日志](logs/r90-retrain-20261207/README.md)

## 参考动作与 R90 走姿对比

左栏是参考动作，右栏是 R90。两栏从第 0 帧同步播放。点击任一动图可查看 50 帧/秒的原速视频；画面下方显示对应时刻的头部侧倾角和左右肩高差。

### 直行 · 3.98 秒

[![直行走姿对比，左为参考动作、右为 R90](docs/assets/demos/r90-vs-reference-straight.gif)](docs/assets/demos/r90-vs-reference-straight.mp4)

### 绕杆 · 13.52 秒

[![绕杆走姿对比，左为参考动作、右为 R90](docs/assets/demos/r90-vs-reference-nominal-01.gif)](docs/assets/demos/r90-vs-reference-nominal-01.mp4)

### 左转 · 5.98 秒

[![左转走姿对比，左为参考动作、右为 R90](docs/assets/demos/r90-vs-reference-left_turn.gif)](docs/assets/demos/r90-vs-reference-left_turn.mp4)

## 官方扰动起点回放

[![R90 完整绕杆，官方种子 20261131](docs/assets/demos/r90.jpg)](docs/assets/demos/r90.mp4)

点击预览播放 13.5 秒原速回放。所选回合的终点误差为官方 40 回合中最大值，3.38 cm。

## 一键复现

激活项目环境后，在仓库根目录运行以下命令。评估与完整复现请使用仓库之外的新目录或空目录。

~~~bash
bash scripts/r90/reproduce_all.sh --check
bash scripts/r90/reproduce_all.sh --eval-only /path/to/course-official /tmp/r90-eval
bash scripts/r90/reproduce_all.sh --full /path/to/course-official /tmp/r90-full
~~~

完整复现需要 CUDA，Cal125 到 R89 的探索性姿态阶段衔接归档产物。官方评分使用冻结 R90 ZIP。详见[固定评估版本与单步命令](docs/versions/r90/README.md)。

## 本地回放与评估

从仓库根目录运行。回放和五场评估默认加载同一份 R90。可以通过 `--checkpoint` 显式选择历史模型。

```bash
conda activate env_q1
export PYTHONPATH="$PWD/courses/pole-weaving:$PWD/shared/supermimic:$PWD/shared/q1-mujoco:$PWD/3rdparty/SuperMimic/src"
python -m pole_task.play --case nominal-01 --gui
python -m pole_task.evaluate --device cpu --output outputs/R90/five.json
```

[学生策略部署 ZIP](courses/pole-weaving/policies/r90/q1_student_posture.zip) · [复评及训练来源](docs/versions/r90/README.md) · [官方逐回合 CSV](docs/versions/r90/evaluation.csv) · [历史训练、配置与回放](README-history.md) · [训练证据与 B2400 历史日志](logs/README.md)

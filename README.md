# Q1 三杆绕行 · R90

当前绕杆主线采用小组自训的 **R90**。从交付 ZIP 解压后，经课程统一评估器复验 **40/40，15/15**，零跌倒、零碰杆。平均水平轨迹误差 2.03 cm，平均终点误差 3.00 cm。两批额外扰动起点各完成 24/24，左转 72/72，右转 48/48。

[![R90 完整绕杆，官方种子 20261131](docs/assets/demos/r90.jpg)](docs/assets/demos/r90.mp4)

点击预览播放 13.5 秒原速回放。所选回合的终点误差为官方 40 回合中最大值，3.38 cm。

## 本地回放与评估

从仓库根目录运行。回放和五场评估默认加载同一份 R90。可以通过 `--checkpoint` 显式选择历史模型。

```bash
conda activate env_q1
export PYTHONPATH="$PWD/courses/pole-weaving:$PWD/shared/supermimic:$PWD/shared/q1-mujoco:$PWD/3rdparty/SuperMimic/src"
python -m pole_task.play --case nominal-01 --gui
python -m pole_task.evaluate --device cpu --output outputs/R90/five.json
```

[学生策略部署 ZIP](courses/pole-weaving/policies/r90/q1_student_posture.zip) · [复评及训练来源](docs/versions/r90/README.md) · [官方逐回合 CSV](docs/versions/r90/evaluation.csv) · [历史训练、配置与回放](README-history.md)

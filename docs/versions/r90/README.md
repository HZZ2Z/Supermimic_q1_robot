# R90 复评与模型来源

小组学生策略从随机初始化开始，经物理标签模仿和 PPO 训练得到基础策略。B-900 属于此前的训练阶段。后续姿态和步态控制继续使用自训模型。R90 在 R89 的摆动脚净空控制上加入经校准的脚踝阻尼，摆动相 0.010 秒、支撑相 0.005 秒。[直接父模型、校准记录哈希与参数](selection.json) · [冻结权重身份](../../../courses/pole-weaving/policies/r90/identity.json)

R90 是用于推理的 TorchScript 导出物。基础训练入口用于重跑历史训练阶段。恢复优化时应选相应的自训父权重及校准记录。训练阶段与历史配置见[训练记录](../../../README-history.md)。

[R86 增益选择记录](calibration.json)。发布目录保留了[校准](training-source/ankle_calibrate.py)、[动作实现](training-source/ankle_damping.py)及[导出](training-source/export_ankle_selection.py)的原始代码快照。开发工作区 V1 的同名文件及其依赖位于 `experiments/reference-posture/`。复做校准需要当时的父权重、运动数据及仿真环境。

## 教师统一入口复评

在已配置项目环境的 Bash 中，从学生仓库根目录设置下列路径。课程仓库使用提交 `2fe66a5867559ad4799e2fab62c4d0431354c37a`，SuperMimic 子模块使用 `118338b19dcd14f768d1e7de5a48d04b78987688`。

```bash
STUDENT_POLICY_DIR="$PWD/courses/pole-weaving/policies/r90"
Q1_COURSE_REPO=/path/to/master_project_q1_robot_soccer
Q1_REPORT="$PWD/outputs/R90/course/evaluation.json"
mkdir -p "$(dirname "$Q1_REPORT")"
cd "$Q1_COURSE_REPO"
export PYTHONPATH="$STUDENT_POLICY_DIR:$PWD/shared/supermimic:$PWD/courses/pole-weaving:$PWD/shared/q1-mujoco"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m course_evaluation --task pole-weaving \
  --policy student_posture:load --checkpoint "$STUDENT_POLICY_DIR/policy.pt" \
  --episodes 40 --device cpu --output "$Q1_REPORT"
```

[正式评估 JSON](evaluation.json) · [正式评估 CSV](evaluation.csv)。这份策略的头部和脚踝快抖较 R65 减轻，步频范围内仍能看到肩线和骨盆扭转。后续摆臂校准未通过预设滑移条件，最终采用 R90。

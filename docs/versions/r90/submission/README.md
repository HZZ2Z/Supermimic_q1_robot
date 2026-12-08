# Q1 绕杆交付清单

本分支包含小组项目的 S 弯绕杆材料，可用于独立复评和合包。

| 内容 | 入口 |
|---|---|
| 冻结策略 | [部署 ZIP](../../../../courses/pole-weaving/policies/r90/q1_student_posture.zip) · [权重校验](../../../../courses/pole-weaving/policies/r90/SHA256SUMS) |
| 官方复评 | [完整 JSON](../evaluation.json) · [逐回合 CSV](../evaluation.csv) · [复现指南和依赖](../README.md) |
| 训练和数据证据 | [日志说明](../../../../logs/README.md) · [归档谱系](../evidence/lineage.json) · [2026-12-07 完整重训](../../../../logs/r90-retrain-20261207/) · [C4 数据核验](data-validation.json) |
| 英文报告 | [绕杆章节](../report/pole-weaving-en.md) · [流程图](../report/policy-pipeline.png) · [学习曲线](../report/learning-curves.png) · [绕杆贡献说明](../report/contribution-draft.md) |
| 小组可合剪素材 | [R90 完整回合](https://cdn.jsdelivr.net/gh/HZZ2Z/Supermimic_q1_robot@d4810c071720857e59a3637850c71503e6db4132/docs/assets/demos/r90.mp4) · [PPO-05 失败回放](../video/PPO-05-seed-20261104-fall.mp4) · [四秒成绩卡](../video/official-40-summary.mp4) · [成绩卡 PNG](../video/official-40-summary.png) |
| 验收 | [验收报告](ACCEPTANCE.md) · [交付文件 SHA-256](SHA256SUMS) · [文件体积清单](FILE_SIZES.csv) |

从仓库根目录使用推荐的一键复现入口：

~~~bash
bash scripts/r90/reproduce_all.sh --check
bash scripts/r90/reproduce_all.sh --eval-only /path/to/course-official /tmp/r90-eval
bash scripts/r90/reproduce_all.sh --full /path/to/course-official /tmp/r90-full
~~~

完整复现需要 CUDA。Cal125 到 R89 的探索性姿态阶段衔接仓库归档产物。官方复评使用冻结 ZIP。单步命令和环境配置见[复现指南](../README.md)。

单独核验冻结文件与官方归档：

~~~bash
sha256sum -c docs/versions/r90/submission/SHA256SUMS
python scripts/r90/verify_release.py
~~~

[双任务首页](../../../../README.md)已收录[双任务结果视频](../../../assets/demos/q1-group-results.mp4)和[小组技术报告](../../../report/q1_humanoid_locomotion_and_ball_control_report.pdf)。三位组员均已审阅并确认报告第 3 节的分工、资源与权重来源及 AI 使用声明。正式评分继续引用本仓库中的冻结策略和官方评估文件。

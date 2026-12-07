# R90 重训日志 · 2026-12-07

本次从随机初始化跑完 C4，经 PPO-01～05、B-900、D1 和 H1。九个入选 checkpoint 的 actor 张量与历史权重逐元素一致。仿真控制步共 17,715,200。RTX 5070 Ti Laptop GPU 上成功训练阶段的墙钟用时合计 90 分 25 秒，包含初始化与开发集评估。同种子复跑检验了复现性。跨训练种子方差仍未测量。

- [原始训练日志 ZIP](training-logs.zip)包含 72 个文件，包括控制台记录、逐轮开发日志、配方、GPU 采样、恢复源码和 D1 首次启动失败的记录。[SHA-256](SHA256SUMS)
- [阶段摘要与入选权重哈希](SUMMARY.json) · [逐阶段时间](stages.tsv) · [硬件信息](hardware.csv) · [GPU 采样](gpu.csv)
- [C4 至 B-900 的权重与开发日志](base/) · [D1/H1 的权重与开发日志](gait/)
- [R86 校准与 R90 重导出](calibration/)包含 144 个新校准回合及对照结果。R86 使用归档的 R78/R64，R90 重导出使用归档的 R89。四条开发路线的状态、参考和动作与原归档一致。课程复评采用[冻结交付 ZIP](../../courses/pole-weaving/policies/r90/q1_student_posture.zip)。

D1 和 H1 的原版步态辅助代码分别位于[历史 D1 目录](../r90-no-warmup/gait-low-lr-d1/)和[历史 H1 目录](../r90-no-warmup/hip-yaw-h1/)。两份文件的 SHA-256 与原训练身份记录完全一致。

# Soccer kicking contribution

The kicking component includes the batched MuJoCo training environment, PPO actor and critic, reward curriculum, policy export, checkpoint selection, baseline and ball-input ablation, 40-episode evaluations and video. The implementation is under `kicking/` at commit `d044b911`.

The course repository (`a16664cc`, SuperMimic `118338b`) supplied the robot, field, sensors, bounded PD controller, student interface and evaluator. Base and Drive started from random weights. All later stages used only checkpoints trained in this project, with online simulation and no demonstration weights or external trajectories.

# Football kicking · supplementary results and methods

Sun Shihao (mc65245). Supplement to Section 2 of the [group report](../../../docs/report/q1_humanoid_locomotion_and_ball_control_report.pdf). Figures and tables are from the author’s kicking chapter. Training settings are reconciled with the [implementation](../../../kicking/) and [archived runs](../experiments/).

## Official results by starting distance

![Verified wins by initial ball distance](distance.png)

| Initial distance | Final | Ball-masked | Baseline | Final mean first touch |
| --- | --- | --- | --- | --- |
| 0.4 m | 12/12 | 12/12 | 8/12 | 0.70 s |
| 0.8 m | 11/12 | 11/12 | 7/12 | 1.19 s |
| 1.5 m | 8/10 | 9/10 | 6/10 | 1.86 s |
| 3.0 m | 5/6 | 2/6 | 3/6 | 3.01 s |

The final, masked and baseline policies used the same starts. Mean first-touch time is for Finish 120.

## Four out-of-bounds episodes

| Seed | Initial case | First touch | Post-touch advance | Episode length | Outcome |
| --- | --- | --- | --- | --- | --- |
| 20261119 | 1.5 m, +60° | 1.76 s | 6.50 m | 10.96 s | out of bounds |
| 20261123 | 3.0 m, 0° | 2.94 s | 5.89 m | 14.04 s | out of bounds |
| 20261135 | 0.8 m, 0° | 1.22 s | 6.14 m | 10.78 s | out of bounds |
| 20261141 | 1.5 m, 0° | 1.81 s | 6.00 m | 20.32 s | out of bounds |

Times are in seconds; advance is measured toward goal after first foot contact. All four trials counted as effective kicks. [Individual trials](../evaluation/kicking.csv)

## Table A1: The 79-dimensional frame of the course student interface

| Index | Content | Dim | Notes |
| --- | --- | --- | --- |
| 0–2 | Projected gravity (body frame) | 3 | Encoder of attitude tilt |
| 3–5 | Angular velocity | 3 | IMU, unnormalised |
| 6–8 | Ball: body-frame x, y and visibility | 3 | After camera model, noise and delay; zeros if unseen |
| 9–10 | Goal vector (body frame) | 2 | (7, 0) minus root position, rotated |
| 11–12 | Yaw sine and cosine | 2 | Avoids angle wrap |
| 13–34 | 22 joint positions relative to neutral | 22 | URDF order: left leg 6, right leg 6, upper body 10 |
| 35–56 | 22 joint velocities × 0.1 | 22 | Course normalisation |
| 57–78 | Previous 22 actions | 22 | Gives the policy its own short memory |

## Table A2: The 77 causal features that form the actor input

| Group | Content | Dim | Gain |
| --- | --- | --- | --- |
| Current | Gravity 3 + angular velocity 3 | 6 | 4, 4, 1 / 0.4, 0.4, 0.4 |
| Current | Goal vector | 2 | 0.14, 0.24 |
| Current | Leg joint positions | 12 | 2.5 |
| Current | Leg joint velocities | 12 | 0.8 |
| Current | Previous leg action | 12 | 2.5 |
| 80 ms earlier | Gravity and angular velocity 6, leg positions 12, previous action 12 | 30 | as above |
| Ball memory | 16-frame mean of ball x, y, visibility | 3 | 0.65, 1.5, 1.0 |
| Total | — | 77 | — |

## Table A3: Reward terms and the stage at which each is active (p is the new best progress, capped at 0.15 m per tick)

| Term | Expression | Stage |
| --- | --- | --- |
| Survival / posture | 0.43 + 0.35(gaze − 1) − 1.8(1 − up) − 0.1 v_z² − 0.016 ‖ω_xy‖² | all |
| Action regulariser | −0.32 Σ(Δa)² − 0.055 Σa² | all |
| Approach (pre-touch) | 2.5 clip(vapp, −0.6, 1.05) + 0.9 gait + 0.7 near − 0.24 min(\|δy\|, 0.6) | all |
| Post-touch balance | 0.72 + 0.18 exp(−3 ‖v_xy‖²) | all |
| First progress trigger | +6 once when goal distance first falls more than 0.012 m below its starting distance; sets got | all |
| Progress and ball speed | kick × (29Δp + 6 hit + 0.28 got × clip(v_ball, 0, 3)) | Drive |
| Aim | aim × got × [clip(v, 0, 1.6) exp(−(w/(0.06 + 0.16 max(v, 0)))²) − 0.33 min(｜w｜, 1)] | Aim |
| Placement | placement × got × clip(vx/0.55, 0, 1) × (exp(−0.5(ŷ/0.82)²) − 0.35) | Placement |
| Crossing | +70 + 35 exp(−(y/0.8)²) for an upright in-mouth crossing after the trigger; −35 for an invalid crossing or side exit | Finish |
| Fall | −12 | all |
| Total scale | × 0.05 | all |

## Table A4: Termination conditions in training and in the official evaluation

| Condition | Training | Evaluation |
| --- | --- | --- |
| Fall | height < 0.255 m, upright < 0.60 or root speed² > 50 | height < 0.2 m, root speed² > 50, or robot base outside the simulation bounds |
| Timeout | 220 control steps (720 in Finish) | 60 s (3,000 control steps) |
| Ball out | Side exit at ｜y｜ > 4.5 m; x > 7.1 m before Finish, x > 7 m in Finish | x < −7 m, or x > 7 m with \|y\| > 1.3 m, or \|y\| > 4.5 m |
| Goal | Finish uses a crossing reward; earlier stages use progress | x > 7 m with \|y\| < 1.3 m held for 50 control steps |

## Table A5: PPO and training hyperparameters for the five runs

| Parameter | Value |
| --- | --- |
| Batch | 512 environments × 32 control steps = 16,384 transitions per update |
| Clip / epochs / minibatch | 0.2 / 4 / 2,048 |
| Discount / GAE | γ = 0.985, λ = 0.95 |
| Learning rates | Initial actor rates: 0.00045 (Base/Drive), 0.00032 (Aim), 0.00016 (Placement), 0.00011 (Finish); critic 0.0015 |
| KL schedule | × 0.77 above 0.028, × 1.15 below 0.012, bounded to [10⁻⁵, 10⁻³] |
| Loss weights | value 0.5; bound penalty 0.4 on \|μ\| > 1.35 |
| Gradient clipping | actor 1.0, critic 2.0; advantages normalised per batch |
| Exploration | Gaussian, σ decays 32% per stage: 0.29, 0.19, 0.092, 0.066 |
| Curriculum | Base and Drive ramp 0 → 1 over 215 updates; refinement stages start at level 1 |
| Physics | 2 ms step, 10 substeps per action, 50 Hz control |

## Table A6: Behaviour across each complete stage, computed from the training logs

| Stage | Transitions | Episode ends | Falls / 1k steps | Mean episode | Advances / 1k | Wall-clock share |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 4,915,200 | 26,432 | 1.65 | 3.68 s | 3.91 | 31.5% |
| Drive | 4,915,200 | 26,270 | 1.65 | 3.70 s | 4.02 | 30.9% |
| Aim | 1,966,080 | 8,820 | 0.12 | 4.34 s | 4.62 | 13.4% |
| Placement | 2,457,600 | 10,805 | 0.02 | 4.39 s | 4.58 | 13.3% |
| Finish | 1,966,080 | 3,560 | 0.01 | 10.30 s | 2.01 | 10.9% |

The Finish row is not directly comparable with the others: the horizon is 14.4 s rather than 4.4 s, so the mean episode and the per-step rates change for mechanical reasons. The row is included to show that the lengthening did not reintroduce falls.

Stage-specific reward terms accumulate from the stage indicated. The selected checkpoint ancestry uses 240 + 120 + 120 + 120 updates at 16,384 transitions per update.

# Soccer kicking

## Controller and training

**Pipeline:** 50 × 79 course sensor history → 77 causal features → PPO actor → 12 leg offsets → bounded PD control → MuJoCo. The policy runs at 50 Hz; each action spans ten 2 ms physics steps.

- Current frame (44 inputs): projected gravity, angular velocity, local goal vector, leg joint positions relative to neutral, leg velocities scaled by 0.1 and previous leg actions.
- History (33): gravity, angular velocity, leg positions and commands from 80 ms earlier, plus a 16-frame mean of ball x, y and visibility. Missing detections contribute zeros. Training models an 87° × 58° field of view, alternate-frame measurements, noise σ = 0.149 + 0.124d at distance d, and a rounded N(6,1) delay clipped to 0–19 ticks.
- Actor: ELU MLP, 77 → 128 → 128 → 64 → 12. Each leg uses scales [0.48, 0.34, 0.36, 0.50, 0.44, 0.60]. The ten upper-body offsets are zero. Sparse projections embed the actor in the course `VisionPolicy`. Joint targets and torques are bounded: τ = clip(Kp(q* − q) − Kd q̇, −τmax, τmax).
- Critic: 86 → 256 → 128 → 64 → 1. Only the critic receives base velocity, true relative ball position and velocity, root height and the reward switch.

PPO with generalized advantage estimation uses likelihood ratio ρ and advantage Â:

`L_clip = E[min(ρÂ, clip(ρ, 0.8, 1.2)Â)]`  
`L = −L_clip + 0.5 L_value + 0.4 mean(ReLU(|μ| − 1.35)²)`

Each update uses 512 environments × 32 control steps, four Adam epochs and minibatches of 2,048. γ = 0.985, λ = 0.95. Gradient norms are capped at 1 for the actor and 2 for the critic. The actor learning rate scales by 0.77 above KL 0.028 or 1.15 below 0.012, bounded to [0.00001, 0.001]; the critic rate is 0.0015. Gaussian exploration falls linearly by about 32% per stage, starting at 0.29 for Base/Drive, 0.19 for Aim, 0.092 for Placement and 0.066 for Finish. Evaluation uses the mean action.

### Reward and stopping rules

Base rewards balance, alignment, smooth actions and approach. A drop of more than 1.2 cm in ball-to-goal distance triggers a +6 bonus and switches from approach to stabilization (m = 1). The course checks physical foot contact separately. Each stage adds to the preceding reward:

1. **Drive:** 29Δp + 6h + 0.28m clip(v,0,3), where Δp is new best progress capped at 0.15 m per tick, h marks the switch and v is forward ball speed toward goal.
2. **Aim:** for lateral speed w, add `1.6m[clip(v,0,1.6) exp(−(w/(0.06+0.16 max(v,0)))²) − 0.33 min(|w|,1)]`.
3. **Placement:** project the shot to x = 7 m: `ŷ = y + (7−x)vy/max(vx,0.15)`. Add `2m clip(vx/0.55,0,1)[exp(−0.5(ŷ/0.82)²)−0.35]`. In 80% of resets, sample near 0.4, 0.8, 1.5 or 3 m and −60°, 0° or 60° with fresh jitter; the rest use continuous ranges.
4. **Finish:** extend the training horizon from 4.4 to 14.4 s so shots can reach the line. Start the ball at x = 2–4.2 m in 25% of resets. Upright post-switch crossings with |y| < 1.3 m earn `70 + 35 exp(−(y/0.8)²)`. Other crossings or side exits cost 35.

Falls cost 12. Scale the full reward by 0.05. Training stops at a boundary, the time limit or a fall (height < 0.255 m, upright component < 0.60 or squared root speed > 50). Public trials retain the course's 60 s limit.

## Data, compute and selection

All samples came from online rollouts on an Intel Core i7-14700KF (Ubuntu 22.04, WSL2). Training used **0 GPU-hours**. The RTX 5070 Ti rendered the video. Each control transition counts once, regardless of optimizer epochs.

| Run | Start | Seed | Updates | Transitions | Episode ends | Train time (s) |
|---|---|---:|---:|---:|---:|---:|
| Base | Random | 7141 | 300 | 4,915,200 | 26,432 | 515.448 |
| Drive | Random | 7141 | 300 | 4,915,200 | 26,270 | 505.490 |
| Aim | Drive 240 | 1963 | 120 | 1,966,080 | 8,820 | 219.033 |
| Placement (line) | Aim 120 | 8317 | 150 | 2,457,600 | 10,805 | 217.955 |
| Finish (goal) | Placement 120 | 9547 | 120 | 1,966,080 | 3,560 | 178.538 |

The training path to Finish 120 used 9,830,400 transitions (98,304,000 physics steps; 954.617 s). All five retained runs total 16,220,160 transitions (162,201,600 physics steps; 1,636.464 logged seconds). Exploration used seed + 1. Totals exclude setup, evaluation, 10 discarded updates after interruptions (163,840 transitions) and five earlier probes (1,507,328 transitions, no weights reused).

After native WSL2 faults, Drive resumed at update 151, Aim at 96 and 106, and Placement at 26 using saved optimizer, simulator and RNG states. Aim finished with eight workers instead of six. Placement continuation and Finish training used `GLIBC_TUNABLES=glibc.cpu.hwcaps=-FMA,-FMA4`; public runs used normal library dispatch.

| Validation seeds | Jitter seed | Selection |
|---|---:|---|
| 663300–663311 | 55831 | Aim 120 led ten candidates (9/12); Base 180 led the independent baseline (7/12). |
| 817300–817347 | 367172 | Placement 120 scored 45/48 versus Aim's 38/48 and beat Placement 90 on time. |
| 927400–927447 | 428187 | Aim 120: 41/48; Placement 120: 42/48; Finish 40, 80 and 120: 44/48, 41/48 and 48/48. |

Earlier public results informed the next experiment. Checkpoints were ranked on separate validation starts by task score, with fewer falls and then faster successes breaking ties in the two 48-case sets. The 48/48 result selected the model; the course result is below. In `learning.pdf`, approach speed is a trailing 15-update mean; the right panel uses only the last validation set.

## Public evaluation

All three runs used seeds 20261103–20261142 with identical starts (position jitter up to 5 cm, yaw jitter up to 5°). Times include verified successes only. Counts are out of 40.

| Policy | Verified | Failure | 95% Wilson CI | Progress | Effective | Goals | Falls / timeout / out | Time (s; n) | Score / 15 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Base 180 | 60% | 40% | 44.6–73.7% | 0.88125 | 39 | 25 | 0 / 1 / 14 | 26.88 (24) | 10.40625 |
| Finish, ball masked | 85% | 15% | 70.9–92.9% | 0.96250 | 40 | 34 | 0 / 0 / 6 | 12.87 (34) | 13.3125 |
| Finish 120 | 90% | 10% | 76.9–96.0% | 0.97500 | 40 | 36 | 0 / 0 / 4 | 11.27 (36) | 13.875 |

**Conversion.** Finish scored 12 more verified goals than Base despite only one more effective kick. On their 22 shared wins it finished 15.91 s faster on average. Base's goal on seed 20261130 lacked recorded foot contact. All four Finish misses were effective kicks, so the score is `10(36/40) + 5(36 + 4 × 0.75)/40 = 13.875`.

**Ball input.** Masking just the three pooled detection channels of Finish 120 without retraining reduced verified goals from 36 to 34. Unmasked versus masked successes were 12/12 vs 12/12 at 0.4 m, 11/12 vs 11/12 at 0.8 m, 8/10 vs 9/10 at 1.5 m and 5/6 vs 2/6 at 3 m. The unmasked controller gained five trials, lost three and saved 1.32 s on average across 31 shared wins. The largest difference occurred at 3 m, but that group contained only six trials.

**Failure.** All four misses went out of bounds. In the video, seed 20261119 reached the ball at 1.76 s and advanced it 6.50 m, but crossed at y = −1.51 m, 0.21 m wide. The 3 m approach in seed 20261121 produced a first touch at 2.786 s and a crossing at y = 0.56 m inside the goal.

**Uncertainty.** Wilson intervals describe rollout uncertainty. Each recipe ran with one training seed. Changes to the horizon, resets and terminal reward occurred together, so the comparison cannot isolate the effect of any one change.

References: Schulman et al., [PPO](https://arxiv.org/abs/1707.06347) and [GAE](https://arxiv.org/abs/1506.02438); [course evaluator](https://github.com/MohismLab/master_project_q1_robot_soccer/tree/a16664cc2ff785dac42943b9ce3b55958f51cd3d).

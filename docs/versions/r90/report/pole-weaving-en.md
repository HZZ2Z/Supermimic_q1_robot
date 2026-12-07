# S-Shaped Pole Weaving

## Framework

The Q1 pole-weaving controller tracks the prescribed alternating-side three-pole trajectory in MuJoCo. At each 50 Hz control step, the policy receives a $10 \times 78$ proprioceptive observation history and a 570-dimensional public motion-goal preview. A learned tracking-residual actor outputs 12 bounded leg-joint residual commands, while the 10 upper-body targets track the public reference with local posture stabilization. Normalized commands are mapped to joint targets executed by low-level PD control. During evaluation, `act()` produces **deterministic outputs** with observation and action noise disabled.

![R90 policy pipeline](policy-pipeline.png)

The final submitted policy (**R90**) is produced without course-provided policy weights, warmup weights, or teacher-model trajectories through four functional stages:

1. **Physics-Label Imitation (C4).** Bounded leg targets are generated from the public motion references using receding-horizon shooting in MuJoCo. Starting from random initialization, the actor minimizes the mean squared error against these labels with AdamW.
2. **Parallel PPO with Reset Perturbations and Gait Refinement (PPO-01–05 → B-900 → D1/H1).** From C4, we run 32-step parallel PPO rollouts optimizing the clipped surrogate objective with generalized advantage estimates $\hat A_t$ and likelihood ratio $r_t = \pi_\theta(a_t \mid s_t) / \pi_{\mathrm{old}}(a_t \mid s_t)$:
   $$
   J_{\mathrm{PPO}}(\theta) = \mathbb{E}_t\left[\min\left(r_t \hat A_t,\ \operatorname{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat A_t\right)\right].
   $$
   The reward combines root-position tracking $w_p \exp(-\lVert p - p_{\mathrm{ref}}\rVert^2 / 0.075^2)$, orientation and joint pose/velocity tracking, foot-slip and action-rate penalties, and a completion bonus. Episodes terminate upon route completion, falls, pole clearance below 0.12 m, or horizontal tracking error exceeding 0.50 m. Exploration uses isotropic Gaussian noise ($\sigma = 0.10$ in PPO-05 and the A/B continuations). During the A/B stage, reset perturbations scale up to $\pm 5\text{ cm}$ in XY and $\pm 5^\circ$ in yaw. Low-learning-rate continuations (D1 and H1) then penalize excess pelvis roll and hip-yaw velocity error to suppress upper-body sway.
3. **Posture Stabilization and Swing-Foot Clearance (R65/R70 → R89).** Using student-generated rollouts, we fit a support-phase estimator and closed-loop waist stabilization (R65/R70) to reduce torso tilt oscillation, followed by swing-phase foot-clearance correction (R89) when estimated support load falls below 0.125.
4. **Support-Aware Ankle Damping and Deterministic Export (R90).** `AnkleDamping` is a **low-level posture stabilization and vibration-suppression controller** acting only on the four ankle joints. It applies a first-order **3 Hz high-pass filter** ($\alpha = 1 - \exp(-2\pi \cdot 3 \cdot 0.02)$) to ankle velocity tracking error and interpolates damping gain via the student-fitted support estimate ($0.010\text{ s}$ in swing, $0.005\text{ s}$ in stance), clamped to $\pm 0.045$ normalized action units. All high-level weaving, turning, and balance decisions remain learned by the neural policy.

## Data, Training, and Experiments

All four imitation label batches (`v1`–`v4`, 48 physics-generated trajectories in total) were produced purely from MuJoCo dynamics and public course references. C4 trained on 3,189 selected control decisions (1,350 `nominal-01`, 496 `straight`, 597 `left_turn`, and 746 `right_turn`), using `v4` for `nominal-01` and `left_turn` and `v2` for `straight` and `right_turn`; `eval-01` was held out from C4 and base PPO training. Subsequent landing/support fitting split student rollouts by start seed (8 training, 2 calibration, 4 test starts per route). Historical B2400 logs that used course warmup weights are physically segregated under `logs/historical-warmup/b2400/` and excluded from R90's ancestry.

Base training used seed `20261103` (C4 through PPO-05) and seed `3102027` (A/B, D1, and H1). Along the selected main chain (PPO-01 through H1), PPO logged 17,715,200 simulator control steps across completed runs (13,399,040 steps at selected checkpoints). In our December 7 same-seed full rerun on one RTX 5070 Ti Laptop GPU, the C4-through-H1 GPU stages took **90 min 25 s** (including setup and validation) and reproduced all nine selected actor state dictionaries element-wise; fresh R86 ankle calibration (144 episodes) and R90 export took 12 min 54 s and reproduced the archived selection and development trajectories. Exact metered GPU-hours across all exploratory intermediate posture steps were not logged. Official evaluation uses single-threaded CPU inference.

![Development learning curves](learning-curves.png)

Development learning curves are shown above, with open circles indicating selected checkpoints (chosen jointly by completion, turn stability, and tracking metrics). Table 1 reports official results on the course evaluator (`master_project_q1_robot_soccer` commit `2fe66a58`, SuperMimic submodule `118338b1`) over all 40 seeded `nominal-01` episodes (`20261103`–`20261142`, $\pm 5\text{ cm}$ XY and $\pm 5^\circ$ yaw jitter).

| Policy | Success | Mean Progress | Failed | Correct Poles (mean) | Completion Time (successes) | Root XY RMSE (mean) | Endpoint Error (mean) | Falls / Collisions | Task Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO-05 (team baseline) | 30/40 | 0.808 | 25% | 2.425 | 13.5 s ($n=30$) | 2.84 cm | 124.95 cm | 10 / 0 | 11.54/15 |
| A-700 ($w_p = 1.00$) | 40/40 | 1.000 | 0% | 3.000 | 13.5 s ($n=40$) | 1.36 cm | 0.55 cm | 0 / 0 | 15.0/15 |
| B-900 ($w_p = 1.25$) | 40/40 | 1.000 | 0% | 3.000 | 13.5 s ($n=40$) | 1.34 cm | 0.25 cm | 0 / 0 | 15.0/15 |
| R89 (immediate parent) | 40/40 | 1.000 | 0% | 3.000 | 13.5 s ($n=40$) | 2.04 cm | 2.98 cm | 0 / 0 | 15.0/15 |
| **R90 (submitted)** | **40/40** | **1.000** | **0%** | **3.000** | **13.5 s ($n=40$)** | **2.03 cm** | **3.00 cm** | **0 / 0** | **15.0/15** |

For the frozen submitted **R90** deployment ZIP (`q1_student_posture.zip`), the 40-episode official rollout success rate has a **Wilson 95% confidence interval of 91.2%–100.0%**. This interval characterizes fixed-policy **rollout uncertainty** over perturbed initial states; because the main chain and each A/B arm were trained with one training-seed schedule (verified by same-seed reproduction rather than multi-seed retraining), **variance across independent training seeds** was not estimated. On additional held-out tests outside the official suite, R90 completed 24/24 starts on two independent perturbed batches, 72/72 left turns, and 48/48 right turns.

We conducted two controlled ablations:
- **Tracking-weight ablation (A-700 vs. B-900).** Starting from identical PPO-05 weights with the same seed (`3102027`) and reset curriculum, raising $w_p$ from 1.00 to 1.25 preserved 40/40 official completion while lowering mean root XY RMSE (1.36 cm → 1.34 cm) and endpoint error (0.55 cm → 0.25 cm).
- **Ankle-damping ablation (R89 vs. R90).** Damping gains were selected on separate development starts (`907101`–`907108`). In paired replays across five routes (six matched starts per route), adding `AnkleDamping` reduced high-frequency ankle error by **0.027°–0.048°** on every route while increasing mean whole-episode foot slip by only **0.00005–0.00081 m/s**.

## Failure Analysis, Limitations, and Reproducibility

Before reset-perturbation training, the team baseline **PPO-05** fell in 10 of 40 official episodes. In seed `20261104` (included in the submission video), an initial $-4.75\text{ cm}$ lateral offset caused early balance loss and a fall at step 79 (1.58 s). Introducing $\pm 5\text{ cm}$ / $\pm 5^\circ$ start perturbations in A/B eliminated all 10 falls, though because subsequent posture stages modified multiple components, the full baseline-to-final gain reflects the complete pipeline rather than a single reward coefficient.

We selected **R90** over B-900 because both earn full official task points (15.0/15) with $>15\times$ margin inside the 50 cm tracking thresholds, whereas R90 substantially reduces high-frequency head and ankle jitter for smoother locomotion. Key limitations remain: (1) R90 trades roughly 0.7 cm of horizontal RMSE and 2.75 cm of endpoint accuracy relative to B-900; (2) step-frequency shoulder and pelvis yaw oscillation is still visible, and post-touchdown slip did not improve uniformly; (3) a follow-up arm-swing calibration was rejected because its foot-slip increase exceeded our development guard; and (4) all validations are in MuJoCo without physical hardware deployment or unmodeled contact/actuator mismatch tests.

**Verification artifacts.** Branch `submission-r90` (final commit `<FILL_FINAL_COMMIT_SHA_AFTER_PUSH>`), frozen policy `policy.pt` (`sha256: f3e384ec7dc4a26afe393327bb64590f0554f2bbc91cd3bd33eb3be95c96ff94`), loader `student_posture.py` (`sha256: 4bf73eb46df1a150d98f141e227d6cf6b707c2781e6e520b0a34ec6451a99ac6`), and deployment archive `q1_student_posture.zip` (`sha256: ccafbd72d0671c76cba89369a652eec37c6f4d9e5c989f18b4ac7aeb7cf4a5c7`). Preflight verification, official 40-episode re-evaluation, and verified pipeline reproduction are exposed through `scripts/r90/reproduce_all.sh` (`--check`, `--eval-only`, and `--full`).
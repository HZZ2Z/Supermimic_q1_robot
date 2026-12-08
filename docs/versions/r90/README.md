# R90 submission and reproduction

**Submitted policy.** R90 is a frozen TorchScript student policy. Its official rollout result is **40/40, 15.0/15**, with 0 falls, 0 pole collisions, root XY RMSE 2.03 cm and endpoint error 3.00 cm. The original evaluator outputs are [evaluation.json](evaluation.json) and [evaluation.csv](evaluation.csv). The [English report section](report/pole-weaving-en.md), [video inserts](video/README.md) and [contribution draft](report/contribution-draft.md) are archived alongside the [final group film](../../assets/demos/q1-group-results.mp4) and [combined technical report](../../report/q1_humanoid_locomotion_and_ball_control_report.pdf).

## Checkpoint and evidence

The complete ancestry is documented by [checkpoint and record SHA-256](evidence/lineage.json), with [training logs](../../../logs/README.md), [compute estimates](../../../logs/r90-no-warmup/compute.csv) and [learning-curve data](../../../logs/r90-no-warmup/learning-curves.csv). In outline:

1. Random C4 imitation from self-generated physics labels, followed by PPO-01–05 and the B-900 continuation. A-700 is the matched control.
2. D1-125, H1-100 and the calibrated waist variant, followed by the causal hip preview fitted on the student's own trajectories. The archived intermediate records trace the natural-motion head, support fit and feedback calibrations.
3. R89 directly supplies the parent policy for R90. R64 supplies the fitted support estimator. R86 used R78 and the same R64 fit to select the swing/stance gains on development seeds. The final exporter applies those gains to R89. The historical B2400 logs live separately under `logs/historical-warmup/b2400/`.

## Recommended reproduction entry point

Run from the student repository with its Python environment active. Use separate new or empty printable ASCII directories outside both repositories. Set Q1_PYTHON to an absolute interpreter path if needed.

~~~bash
bash scripts/r90/reproduce_all.sh --check
bash scripts/r90/reproduce_all.sh --eval-only /path/to/course-official /tmp/r90-eval
bash scripts/r90/reproduce_all.sh --full /path/to/course-official /tmp/r90-full
~~~

| Mode | Scope | Typical time |
|---|---|---|
| check | Checksums, official archive, C4 data, training entry points, CPU gait preflights and calibration imports | Under one minute |
| eval-only | Official 40-case rerun from the frozen ZIP and complete per-episode comparison | A few CPU minutes |
| full | C4 through H1 and Cal125, fresh R86 calibration and R90 export verification, then evaluation of the frozen ZIP | About 105 minutes with CUDA |

The full run keeps training under retrain and calibration under calibration in the output directory. The Cal125-to-R89 exploratory posture DAG is represented by the registered archived inputs. R86 and R90 export reuse the archived R78, R64 and R89. The generated export is compared with the frozen R90 on its four development routes. Official scoring uses the frozen ZIP and writes new results under official.

## Environment and official evaluation

Use Linux x86-64 with Python 3.11.18 and the [pinned environment](requirements-lock.txt). Install from the student root with `python -m pip install -r docs/versions/r90/requirements-lock.txt`. The archived CUDA PyTorch wheel was used for CPU evaluation. GPU training also requires a compatible NVIDIA driver and CUDA runtime.

```bash
git clone https://github.com/MohismLab/master_project_q1_robot_soccer.git course-official
git -C course-official checkout 2fe66a5867559ad4799e2fab62c4d0431354c37a
git -C course-official submodule update --init 3rdparty/SuperMimic
bash scripts/r90/evaluate.sh course-official /tmp/R90-course-rerun
python scripts/r90/verify_release.py --official /tmp/R90-course-rerun/official
```

The script requires the pinned course commit and SuperMimic submodule `118338b19dcd14f768d1e7de5a48d04b78987688`. It verifies the original policy ZIP, extracts into `unpacked_policy/` and calls the original `python -m course_evaluation` for all 40 seeds. The wrapper keeps the SuperMimic motion cache in the requested output directory. Use a short ASCII output path. The raw reports retain the evaluator's absolute paths as run metadata.

## Training and final export

Run the following commands from the repository root. Use a disposable checkout for commands that create or overwrite experiment outputs.

```bash
source scripts/r90/env.sh
bash scripts/r90/train_base.sh --check
python scripts/r90/check_data.py
# Run manually on a CUDA training machine.
bash scripts/r90/train_base.sh /tmp/R90-retrain-base
python -m q1_supermimic.train --check
python -m pole_task.training --config courses/pole-weaving/pole_task/config-gait-low-lr.json --preflight-only
python -m pole_task.training --config courses/pole-weaving/pole_task/config-hip-yaw.json --preflight-only
```

The two gait configurations dispatch to their archived trainer snapshots and hash-check the specified parents. Omit `--preflight-only` to start one continuation from its archived parent. The B-900 training entry remains the default base continuation. The configurations and source logs contain the seeds, chosen updates and recorded selection criteria. C4 labels can be regenerated with the data-batch snapshot generators. `check_data.py` verifies the existing labels and their generator hashes. For posture-stage provenance see [the stage index](../../../experiments/reference-posture/README.md).

```bash
# The archived training.json allows exact resumption of the seven-gain calibration.
python experiments/reference-posture/ankle_calibrate.py
python experiments/reference-posture/export_ankle_selection.py
```

In a disposable checkout, move `outputs/reference-posture-1205/ankle-calibration-r86/training.json` to a separate scratch directory before starting the calibration to recompute all trials from scratch. The R90 exporter writes `outputs/reference-posture-1205/clearance-damping-r90/100-policy.pt`. The fresh export was checked against the original R90 for identical states, actions and references on the four development routes. TorchScript re-serialization can change the file digest. Use the original frozen ZIP for official evaluation and submission.

The [2026-12-07 same-seed retraining archive](../../../logs/r90-retrain-20261207/) records the complete C4-to-H1 rerun. The original D1/H1 gait-helper files match the hashes in their recorded identities, and all nine selected actor state dictionaries matched the historical tensors exactly. The fresh R86 calibration also reproduced the archived records. See the [submission index](submission/README.md) for the complete set of artifacts.

The earlier fixed-development waist calibration can be repackaged from its hash-matched original search record:

~~~bash
python experiments/posture-calibration/q1_make_calibrated.py \
  outputs/pose-optimization-1205 logs/r90-no-warmup/hip-yaw-h1/best.pt \
  /tmp/R90-rebuilt-cal125 fixed-dev
~~~

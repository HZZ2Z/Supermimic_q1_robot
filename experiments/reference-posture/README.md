# R90 posture training and calibration source

[Verified lineage and SHA-256](../../docs/versions/r90/evidence/lineage.json) records the actual weight inputs and original source records. The archive preserves selected checkpoints and the trace files directly cited in those records. Unselected checkpoints and large intermediate caches are omitted. Development commands write their normal relative paths under `outputs/`.

| Stage | Source |
|---|---|
| Student base architecture and physics-label/PPO workflow | [scratch-physics](../scratch-physics) and the exact per-run [trainer snapshots](../../logs/r90-no-warmup) |
| Causal hip preview from student traces | [landing-response](../landing-response) |
| Natural-motion head, PPO and refits | [distill.py](distill.py), [refine.py](refine.py), [fit_hip_roll.py](fit_hip_roll.py), [fit_contact_head.py](fit_contact_head.py), [coronal_search.py](coronal_search.py), [waist_response.py](waist_response.py) and [waist_closed_loop.py](waist_closed_loop.py) |
| Landing predictor and clearance | [landing_starts_fit.py](landing_starts_fit.py), [landing_triggers.py](landing_triggers.py) and [landing_stream.py](landing_stream.py) |
| Support-based ankle damping design, calibration and final export | [ankle_damping.py](ankle_damping.py), [ankle_calibrate.py](ankle_calibrate.py) and [export_ankle_selection.py](export_ankle_selection.py) |
| Official evaluation and reproducible release commands | [R90 submission README](../../docs/versions/r90/README.md) |

The final checkpoint requires only the bundled student TorchScript and loader. Sourcing `scripts/r90/env.sh` exposes the relative student paths for experiment replay and export. The raw historical records keep the paths printed when the runs were created.

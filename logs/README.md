# Training logs and provenance

**R90 is the submitted, independently trained no-warmup pole-weaving policy.** Its original development records, configuration snapshots, and selected checkpoints are under [r90-no-warmup/](r90-no-warmup/). Its training did not initialize from course warmup or teacher/demonstration weights, load them to generate labels, or use teacher-model trajectories.

**B2400 used course warmup weights and is historical only.** Its legacy experiment logs are physically segregated under [historical-warmup/b2400/](historical-warmup/b2400/). The original log contents and configuration paths are retained as evidence. B2400 is outside the R90 ancestry.

The [2026-12-07 retraining archive](r90-retrain-20261207/) contains a complete same-seed rerun from C4 through H1, measured stage times, recovered gait helpers, and fresh R86/R90 calibration and export evidence.

The [R90 lineage and artifact hashes](../docs/versions/r90/evidence/lineage.json) follow the policies and calibrated components by SHA-256. The [training curves](r90-no-warmup/learning-curves.csv) and [compute records](r90-no-warmup/compute.csv) were derived from the original JSONL, with blank cells for unavailable measurements.

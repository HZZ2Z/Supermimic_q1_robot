"""Load and verify all original C4 label reports and data without training."""
import json
from pathlib import Path
import runpy

from pole_task import COURSE_ROOT
from pole_task.source_training import load_training_cases


def main():
    config = json.loads((COURSE_ROOT / "pole_task/config-scratch-b.json").read_text())
    config["evaluation_case_ids"] = []
    _, _, cases = load_training_cases(config, manifest_path=Path(config["manifest"]))
    loader = runpy.run_path("logs/r90-no-warmup/physics-c4/trainer.py")["load_labels"]
    datasets = sorted(Path("experiments/scratch-physics/data").glob("v[1-4]"))
    values, groups, early, selected = loader(
        datasets, config, {case.case_id: case for case in cases}, "cpu", select_sources=True
    )
    counts = {case: len(group) for case, group in zip(selected, groups)}
    assert counts == {"nominal-01": 1350, "straight": 496, "left_turn": 597, "right_turn": 746}
    assert len(values["history"]) == sum(counts.values())
    print(json.dumps({"examples": len(values["history"]), "by_case": counts,
                      "sources": {name: Path(path).name for name, path in selected.items()}}, indent=2))


if __name__ == "__main__":
    main()

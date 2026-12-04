"""Resolve the pole-weaving profile without loading simulation or model dependencies."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

from . import ROOT


@dataclass(frozen=True)
class TrainingProfile:
    name: str
    config_path: Path
    output_root: Path
    model_contract: str
    checkpoint_format: str


SOURCE_CHECKPOINT_FORMAT = "supermimic_pole_weaving_profile_v1"
SCRATCH_CHECKPOINT_FORMAT = "supermimic_pole_weaving_scratch_v1"


def checkpoint_format(config: dict) -> str:
    initialization = config.get("initialization", "source_warmup")
    if initialization == "random":
        return SCRATCH_CHECKPOINT_FORMAT
    if initialization == "source_warmup":
        return SOURCE_CHECKPOINT_FORMAT
    raise ValueError(f"Unknown pole initialization: {initialization!r}")


DEFAULT_TRAINING_CONFIG = "courses/pole-weaving/pole_task/config-b900.json"


_PROFILE_DEFAULTS = {
    "pole-weaving": {
        "config": DEFAULT_TRAINING_CONFIG,
        "output_key": "output_root",
        "model_contract": "source-q1-course-v1",
    },
}


def _resolve_path(value: str | Path, root: Path) -> Path:
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def resolve_profile(
    name: str = "pole-weaving",
    config_path: str | Path | None = None,
    *,
    project_root: Path = ROOT,
) -> TrainingProfile:
    """Resolve config and output ownership for pole-weaving."""
    if name not in _PROFILE_DEFAULTS:
        raise ValueError(f"Unknown SuperMimic profile {name!r}; choose pole-weaving")
    root = Path(project_root).resolve()
    defaults = _PROFILE_DEFAULTS[name]
    resolved_config = _resolve_path(config_path or defaults["config"], root)
    if not resolved_config.is_file():
        raise FileNotFoundError(f"{name} profile config does not exist: {resolved_config}")
    config = json.loads(resolved_config.read_text())
    output_value = config.get(defaults["output_key"])
    if not isinstance(output_value, str) or not output_value:
        raise ValueError(f"{name} profile requires config field {defaults['output_key']!r}")
    output_root = _resolve_path(output_value, root)
    logs_root = (root / "logs").resolve()
    if output_root == logs_root or logs_root not in output_root.parents:
        raise ValueError(f"{name} profile output must stay inside {logs_root}")

    return TrainingProfile(
        name=name,
        config_path=resolved_config,
        output_root=output_root,
        model_contract=defaults["model_contract"],
        checkpoint_format=checkpoint_format(config),
    )

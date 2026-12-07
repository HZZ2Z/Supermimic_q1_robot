"""Source task 7.7 pole-profile training, resume, and checkpoint selection.

The default recipe strictly restores the registered warmup. Scratch runs use a
separate checkpoint format and learn first on gait clips, then the S course.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import subprocess
import time

import numpy as np
import torch
from supermimic.reward_tuning import RewardTuningCfg
from supermimic.checkpoint import atomic_save
from q1_supermimic.profiles import (
    DEFAULT_TRAINING_CONFIG, SOURCE_CHECKPOINT_FORMAT, SCRATCH_CHECKPOINT_FORMAT,
    checkpoint_format, resolve_profile,
)

from . import COURSE_ROOT, ROOT, project_path
from .data import (
    CourseCase,
    PoleMotions,
    load_course,
    load_retention,
    write_vendor_motion,
)
from .wandb_metrics import training_scalars
from .foot_contact import FOOT_CONTACT_VERSION, foot_slip_limits, foot_slip_passes
from .arm_swing import (arm_swing_settings, configure_arm_actor, arm_selection_score,
                        update_regression_guard)
from .startup import StartupPolicySampler, probe_starts
from .preflight import preflight
from .source import verify_source_manifest
from .source_checkpoint import LoadedSourcePole, load_source_pole, random_source_pole
from .source_profile import SOURCE_HISTORY_FRAMES, SourcePoleRobot
from .source_recipe import (
    SourceRecipe,
    SourceStage,
    freeze_pole_input_columns,
    resolve_source_recipe,
)
from .source_runtime import (
    configured_reward_tuning,
    validate_start_sampling,
    stratified_start_frame,
    SourceEpisode,
    SourcePoleSuperMimic,
    evaluate_source_cases,
    make_source_replay,
    run_source_episode,
)


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


@dataclass
class TrainingBudget:
    """Bounded environment interaction accounting."""

    maximum_steps: int
    steps: int = 0

    def charge(self, steps: int) -> None:
        self.steps += int(steps)
        if self.steps > self.maximum_steps:
            raise RuntimeError(
                f"Pole training exceeded its environment-step budget: "
                f"{self.steps} > {self.maximum_steps}"
            )

    def remaining(self) -> int:
        return max(0, self.maximum_steps - self.steps)


def retention_case(name: str, *, manifest_path: Path) -> CourseCase:
    qpos = load_retention(name, manifest_path=manifest_path)
    path = manifest_path.parent / "references" / f"{name}.npz"
    return CourseCase(
        name,
        "retention",
        np.array([[100, 0], [102, 0], [104, 0]], dtype=np.float32),
        qpos,
        path,
        digest(path),
    )


def load_training_cases(
    config: dict, *, manifest_path: Path
) -> tuple[list[CourseCase], list[CourseCase], list[CourseCase]]:
    """Return (training, evaluation, all) paired cases in catalog order."""
    retention_ids = set(config.get("retention_case_ids", []))
    training: list[CourseCase] = []
    for case_id in config.get("training_case_ids", []):
        if case_id in retention_ids:
            case = retention_case(case_id, manifest_path=manifest_path)
        else:
            case = load_course(case_id, manifest_path=manifest_path)
        if case.split == "held_out":
            raise ValueError(f"Held-out pole case {case_id} cannot enter training data")
        training.append(case)
    evaluation = [
        load_course(case_id, manifest_path=manifest_path)
        for case_id in config.get("evaluation_case_ids", [])
    ]
    held_out = {case.case_id for case in evaluation}
    overlap = held_out.intersection(case.case_id for case in training)
    if overlap:
        raise ValueError(f"Pole cases are both trained and evaluated: {sorted(overlap)}")
    all_cases = training + evaluation
    if not all_cases:
        raise ValueError("Pole training needs at least one registered paired case")
    return training, evaluation, all_cases


def _checkpoint_identity(
    *,
    config: dict,
    config_path: Path,
    recipe: SourceRecipe,
    loaded: LoadedSourcePole,
    manifest_path: Path,
    training: list[CourseCase],
    evaluation: list[CourseCase],
    seed: int,
    device: str,
    resume_checkpoint: Path | None,
) -> dict:
    return {
        "format": checkpoint_format(config),
        "profile": "pole-weaving",
        "foot_contact_version": FOOT_CONTACT_VERSION,
        "reward_tuning": asdict(configured_reward_tuning(config)),
        "arm_swing": arm_swing_settings(config),
        "seed": seed,
        "device": device,
        "initialization": config.get("initialization", "source_warmup"),
        "config_path": str(config_path),
        "config_sha256": digest(config_path),
        "source_revision": recipe.source_revision,
        "source_warmup_checkpoint_id": recipe.warmup_checkpoint_id,
        "source_warmup_checkpoint_path": loaded.provenance.get("warmup_checkpoint_path"),
        "source_warmup_checkpoint_sha256": recipe.warmup_checkpoint_sha256,
        "source_final_checkpoint_id": recipe.final_checkpoint_id,
        "source_final_checkpoint_sha256": recipe.final_checkpoint_sha256,
        "source_final_checkpoint_loaded": False,
        "source_config": loaded.provenance.get("source_config"),
        "source_config_sha256": loaded.provenance.get("source_config_sha256"),
        "source_state_dict_mapping": loaded.provenance.get("state_dict_mapping"),
        "robot_xml_sha256": loaded.provenance["robot_xml_sha256"],
        "data_manifest": str(manifest_path),
        "data_manifest_sha256": digest(manifest_path),
        "data_split": {
            "train": {case.case_id: case.identity for case in training},
            "held_out": {case.case_id: case.identity for case in evaluation},
        },
        "recipe": recipe.to_dict(),
        "started_unix": time.time(),
        "resume_checkpoint": str(resume_checkpoint.resolve()) if resume_checkpoint else None,
        "resume_checkpoint_sha256": digest(resume_checkpoint) if resume_checkpoint else None,
    }


def _make_optimizers(algorithm, recipe: SourceRecipe) -> None:
    """Replace vendor defaults with the exact registered Adam settings."""
    for name, settings in (
        ("model", recipe.model_optimizer),
        ("critic", recipe.critic_optimizer),
        ("actor", recipe.actor_optimizer),
    ):
        parameters = getattr(algorithm, f"{name}").parameters()
        optimizer = torch.optim.Adam(
            parameters,
            lr=settings.learning_rate,
            betas=settings.betas,
            eps=settings.eps,
            weight_decay=settings.weight_decay,
        )
        setattr(algorithm, f"{name}_optimizer", optimizer)


def _resume_actor_lr_scale(payload: dict | None, requested: float | None) -> float:
    inherited = payload["identity"].get("actor_learning_rate_scale", 1.0) if payload else 1.0
    for value in (inherited, requested):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not 0 < value <= 1
        ):
            raise ValueError("Actor learning-rate scale must be finite and in (0, 1]")
    if inherited is None:
        raise ValueError("Checkpoint actor learning-rate scale cannot be null")
    if (requested is not None or inherited != 1.0) and (
        payload is None or payload["stage"] != "actor"
    ):
        raise ValueError("Actor learning-rate scaling requires an Actor-stage resume checkpoint")
    return float(inherited if requested is None else requested)


def _resume_actor_patience(payload: dict | None) -> int:
    if payload is None:
        return 0
    scope = payload["identity"].get("patience_scope")
    if scope is None:
        # Legacy counters mix warmup and Actor evaluations; their split is not recoverable.
        return 0
    if scope != "actor":
        raise ValueError(f"Unsupported checkpoint patience scope: {scope!r}")
    patience = payload.get("patience")
    if isinstance(patience, bool) or not isinstance(patience, int) or patience < 0:
        raise ValueError("Checkpoint Actor patience must be a nonnegative integer")
    return patience if payload["stage"] == "actor" else 0


def _runtime_recipe(
    recipe: SourceRecipe, payload: dict | None = None, actor_end_update: int | None = None,
) -> SourceRecipe:
    """Extend only Actor duration; keep the registered recipe unchanged in checkpoints."""
    inherited = payload["identity"].get("actor_end_update", recipe.total_updates) if payload else recipe.total_updates
    for value in (inherited, actor_end_update):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < recipe.total_updates
        ):
            raise ValueError(f"Actor end update must be an integer >= {recipe.total_updates}")
    if inherited is None:
        raise ValueError("Checkpoint Actor end update cannot be null")
    if (actor_end_update is not None or inherited > recipe.total_updates) and (
        payload is None or payload["stage"] != "actor"
    ):
        raise ValueError("Actor budget extension requires an Actor-stage resume checkpoint")
    if actor_end_update is not None and actor_end_update < inherited:
        raise ValueError("Actor end update cannot shrink the checkpoint budget")
    end = inherited if actor_end_update is None else actor_end_update
    if end == recipe.total_updates:
        return recipe
    warmup, actor = recipe.stages
    return replace(recipe, stages=(warmup, replace(
        actor, updates=end - actor.start_update + 1, end_update=end,
    )))


def validate_scratch_lineage(identity: dict, config: dict) -> None:
    if (identity.get("initialization") != "random" or config.get("initialization") != "random"
            or identity.get("format") != SCRATCH_CHECKPOINT_FORMAT
            or identity.get("source_final_checkpoint_loaded") is not False
            or identity.get("source_warmup_checkpoint_sha256", "missing") is not None
            or identity.get("source_warmup_checkpoint_path", "missing") is not None):
        raise ValueError("Scratch checkpoint must record random initialization without source weights")


def validate_resume_payload(
    payload: dict,
    *,
    config: dict,
    config_path: Path,
    recipe: SourceRecipe,
    manifest_path: Path,
    source_manifest_path: Path,
) -> int:
    """Validate a project-trained checkpoint and return completed updates."""
    if not isinstance(payload, dict):
        raise ValueError("Resume checkpoint must be a mapping")
    if payload.get("format") != checkpoint_format(config):
        raise ValueError(
            "Resume checkpoint is not a project-trained pole-profile checkpoint "
            f"({checkpoint_format(config)!r})"
        )
    identity = payload.get("identity")
    if not isinstance(identity, dict):
        raise ValueError("Resume checkpoint is missing its pole-profile identity")
    if identity.get("profile") != "pole-weaving":
        raise ValueError("Resume checkpoint profile is not pole-weaving")
    if payload["format"] == SCRATCH_CHECKPOINT_FORMAT:
        validate_scratch_lineage(identity, payload.get("config", {}))
    saved_tuning = identity.get("reward_tuning")
    if (identity.get("foot_contact_version") != FOOT_CONTACT_VERSION
            or not isinstance(saved_tuning, dict)
            or RewardTuningCfg(**saved_tuning) != configured_reward_tuning(config)):
        raise ValueError("Resume checkpoint foot-contact physics or reward tuning differs from this run")
    if identity.get("arm_swing", arm_swing_settings()) != arm_swing_settings(config):
        raise ValueError("Resume checkpoint arm-swing inputs or recovery sampling differs")
    if identity.get("source_final_checkpoint_loaded") is not False:
        raise ValueError("Resume checkpoint does not prove the source final actor was never loaded")
    if identity.get("source_warmup_checkpoint_sha256") != recipe.warmup_checkpoint_sha256:
        raise ValueError("Resume checkpoint was initialized from a different source warmup")
    if identity.get("source_revision") != recipe.source_revision:
        raise ValueError("Resume checkpoint source revision differs from the registered task")
    source_manifest = json.loads(Path(source_manifest_path).read_text())
    if identity.get("robot_xml_sha256") != source_manifest["robot_contract"]["xml_sha256"]:
        raise ValueError("Resume checkpoint robot XML hash differs from the source contract")
    if identity.get("data_manifest_sha256") != digest(manifest_path):
        raise ValueError("Resume checkpoint was trained on a different pole data manifest")
    if identity.get("config_sha256") != digest(config_path) or payload.get("config") != config:
        raise ValueError("Resume checkpoint configuration differs from the requested pole run")
    if payload.get("recipe") != recipe.to_dict():
        raise ValueError("Resume checkpoint training recipe differs from the registered source recipe")
    runtime_recipe = _runtime_recipe(recipe, payload)
    update = payload.get("update")
    if isinstance(update, bool) or not isinstance(update, int) or not 0 <= update <= runtime_recipe.total_updates:
        raise ValueError(
            f"Resume update must be an integer in 0..{runtime_recipe.total_updates}, got {update!r}"
        )
    stage = payload.get("stage")
    expected = runtime_recipe.stage_for_update(max(1, update)).name
    if stage != expected:
        raise ValueError(
            f"Resume checkpoint stage {stage!r} disagrees with update {update} "
            f"(expected {expected!r})"
        )
    _resume_actor_lr_scale(payload, None)
    _resume_actor_patience(payload)
    return update


def load_resume_checkpoint(
    path: Path,
    *,
    config: dict,
    config_path: Path,
    recipe: SourceRecipe,
    manifest_path: Path,
    source_manifest_path: Path,
    actor_end_update: int | None = None,
) -> tuple[dict, int]:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Pole resume checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    update = validate_resume_payload(
        payload,
        config=config,
        config_path=config_path,
        recipe=recipe,
        manifest_path=manifest_path,
        source_manifest_path=source_manifest_path,
    )
    runtime_recipe = _runtime_recipe(recipe, payload, actor_end_update)
    if update >= runtime_recipe.total_updates:
        raise ValueError(
            f"Resume checkpoint has already completed all {runtime_recipe.total_updates} updates"
        )
    return payload, update


def checkpoint_payload(
    *,
    algorithm,
    recipe: SourceRecipe,
    config: dict,
    identity: dict,
    update: int,
    stage: SourceStage,
    best_score: float,
    patience: int,
    evaluation: dict | None = None,
    arm_experiment_state: dict | None = None,
) -> dict:
    return {
        "format": checkpoint_format(config),
        "profile": "pole-weaving",
        "stage": stage.name,
        "update": int(update),
        "actor": algorithm.actor.state_dict(),
        "model": algorithm.model.state_dict(),
        "critic": algorithm.critic.state_dict(),
        "actor_optimizer": algorithm.actor_optimizer.state_dict(),
        "model_optimizer": algorithm.model_optimizer.state_dict(),
        "critic_optimizer": algorithm.critic_optimizer.state_dict(),
        "config": config,
        "recipe": recipe.to_dict(),
        "identity": identity,
        "best_score": float(best_score),
        "patience": int(patience),
        "evaluation": evaluation,
        "arm_experiment_state": arm_experiment_state,
    }


def checkpoint_output_hashes(run_dir: Path) -> dict[str, str]:
    """Hash every published checkpoint so a run's output is auditable."""
    return {
        f"{name}_checkpoint_sha256": digest(path)
        for name, path in (
            ("best", Path(run_dir) / "best.pt"),
            ("latest", Path(run_dir) / "latest.pt"),
        )
        if path.is_file()
    }


def select_checkpoint(run_dir: Path, *, prefer_best: bool = True) -> Path:
    """Select a project-trained checkpoint without any source/soccer fallback."""
    run_dir = Path(run_dir).resolve()
    names = ("best.pt", "latest.pt") if prefer_best else ("latest.pt", "best.pt")
    for name in names:
        path = run_dir / name
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"No project-trained pole checkpoint (best.pt/latest.pt) in {run_dir}"
    )


def source_acceptance(reports: dict, config: dict) -> bool:
    """Route and foot-slip acceptance used to select the best checkpoint."""
    endpoint_limit = float(config.get("course_success_endpoint_m", 0.5))
    rmse_limit = float(config.get("course_success_rmse_m", 0.5))
    retention_limit = float(config.get("retention_rmse_m", 0.3))
    foot_slip_limits(config)
    for case_id in config.get("evaluation_case_ids", []) + ["nominal-01"]:
        row = reports.get(case_id)
        if row is None:
            return False
        if (
            not row["route_completed"]
            or row["pole_collision"]
            or row["fall"]
            or row["endpoint_distance_m"] > endpoint_limit
            or row["root_xy_rmse_m"] > rmse_limit
            or not math.isfinite(row["endpoint_distance_m"])
            or not math.isfinite(row["root_xy_rmse_m"])
            or not foot_slip_passes(row, config)
        ):
            return False
    for case_id in config.get("retention_case_ids", []):
        row = reports.get(case_id)
        if (row is None or row["fall"] or row["root_xy_rmse_m"] > retention_limit
                or not math.isfinite(row["root_xy_rmse_m"]) or not foot_slip_passes(row, config)):
            return False
    return True


def evaluation_score(reports: dict, config: dict) -> float:
    """Equal-weight normalized route error, loaded slip speed and slip fraction."""
    if not source_acceptance(reports, config):
        return float("inf")
    mean_limit, fraction_limit = foot_slip_limits(config)
    retention = set(config.get("retention_case_ids", []))
    cases = dict.fromkeys(["nominal-01", *config.get("evaluation_case_ids", []),
                           *config.get("retention_case_ids", [])])
    scores = []
    for case_id in cases:
        row = reports[case_id]
        rmse_limit = float(config.get("retention_rmse_m", 0.3) if case_id in retention
                           else config.get("course_success_rmse_m", 0.5))
        if not math.isfinite(rmse_limit) or rmse_limit <= 0:
            raise ValueError("Route RMSE limits must be finite and positive")
        scores.append(row["root_xy_rmse_m"] / rmse_limit
                      + row["foot_slip_mean_m_s"] / mean_limit
                      + row["foot_slip_fraction"] / fraction_limit)
    return sum(scores) / len(scores)


def evaluation_cases_for(config: dict, cases: list[CourseCase]) -> list[CourseCase]:
    """Return every case required by source acceptance in registered order."""
    by_id = {case.case_id: case for case in cases}
    required = [
        "nominal-01",
        *config.get("evaluation_case_ids", []),
        *config.get("retention_case_ids", []),
    ]
    missing = [case_id for case_id in required if case_id not in by_id]
    if missing:
        raise ValueError(f"Acceptance cases are missing: {missing}")
    return [by_id[case_id] for case_id in required]


def _collect_episodes(
    actor,
    robot: SourcePoleRobot,
    motions: PoleMotions,
    cases: list[CourseCase],
    run_dir: Path,
    *,
    stage: SourceStage,
    seed: int,
    device: str,
    episode_counts: dict[str, int],
    action_noise: float,
    budget: TrainingBudget,
    config: dict | None = None,
    collection_update: int = 0,
) -> list[SourceEpisode]:
    clip_by_case = {case.case_id: index for index, case in enumerate(motions.cases)}
    episodes: list[SourceEpisode] = []
    config = config or {}
    mode = validate_start_sampling(config)
    intervals = int(config.get("actor_collection_interval", 25))
    for case in cases:
        count = int(episode_counts.get(case.case_id, 0))
        if count <= 0:
            continue
        if budget.remaining() <= 0:
            raise RuntimeError("Pole training has no environment-step budget for collection")
        for index in range(count):
            start = None
            if stage.actor_updates_enabled and mode == "stratified_4":
                reserve_zero = (config.get("startup_sampling", False)
                                and (stage.name == "gait" or case.case_id == "nominal-01"))
                if reserve_zero and index == 0:
                    start = 0
                else:
                    reserved = int(reserve_zero)
                    start = stratified_start_frame(case.control_steps,
                        (collection_update - stage.start_update) // intervals, count - reserved,
                        index - reserved, seed + index)
            episode = run_source_episode(
                actor,
                robot,
                motions,
                case,
                clip_by_case[case.case_id],
                run_dir / f"collection-{case.case_id}.xml",
                start_frame=start,
                seed=seed + index,
                device=device,
                action_noise=action_noise,
                max_steps=config.get("gait_segment_steps") if config.get("initialization") == "random" and stage.name == "gait" else None,
                observation_noise=True,
                clean_policy_actions=True,
                reward_tuning=configured_reward_tuning(config),
                randomize=stage.randomize,
                continue_after_push=arm_swing_settings(config)["continue_after_push"],
            )
            budget.charge(episode.steps)
            episodes.append(episode)
    if not episodes:
        raise ValueError("Pole training collection produced no episodes")
    with (run_dir / "collection.jsonl").open("a") as stream:
        for episode in episodes:
            flags = np.asarray([t["boundary"] for t in episode.transitions], dtype=bool)
            windows = {}
            for name, length, offset in (("model", 8, 0), ("policy", 10, 9)):
                windows[name] = [int(episode.frames[i + offset]) for i in range(max(0, len(flags) - length + 1))
                                 if not flags[i:i + length - 1].any()]
            if config.get("startup_sampling"):
                boundaries = np.flatnonzero(flags)
                before_reset = int(boundaries[0]) + 1 if boundaries.size else episode.steps
                early = episode.frames[:min(before_reset, SOURCE_HISTORY_FRAMES)]
                windows["policy"] = sorted(set(windows["policy"]).union(map(int, early)))
            action_stats = {}
            if config.get("bounded_actions"):
                absolute = np.abs(episode.actions)
                action_stats = {"executed_action_abs_max": float(absolute.max()),
                                "action_at_limit_fraction": float((absolute >= 1).mean())}
            stream.write(json.dumps({**action_stats, "collection_update": collection_update, "case_id": episode.case.case_id,
                "start_frame": episode.start_frame, "end_frame_exclusive": int(episode.frames[-1]) + 1,
                "steps": episode.steps, "valid_window_frames": windows,
                "push_count": episode.result.get("push_count", 0),
                "post_push_steps": episode.result.get("post_push_steps", 0)}) + "\n")
    return episodes


def _has_policy_window(episode: SourceEpisode, *, skip_first=False) -> bool:
    # A boundary on the last row is valid, as in TemporalReplay.sample.
    flags = episode.boundaries[int(skip_first):]
    ends = np.flatnonzero(flags) + 1
    return bool(np.any(np.diff(np.r_[0, ends, len(flags)]) >= SOURCE_HISTORY_FRAMES))


def _episode_counts(config: dict, training: list[CourseCase]) -> dict[str, int]:
    nominal = int(config.get("collection_episodes", 1))
    retention = int(config.get("retention_collection_episodes", 1))
    return {
        case.case_id: nominal if case.split == "train" else retention
        for case in training
    }


def _evaluate(
    actor,
    robot: SourcePoleRobot,
    motions: PoleMotions,
    cases: list[CourseCase],
    run_dir: Path,
    *,
    seed: int,
    device: str,
    budget: TrainingBudget,
    config: dict,
) -> dict:
    reports = evaluate_source_cases(
        actor,
        robot,
        motions,
        cases,
        run_dir / "evaluation.xml",
        device=device,
        seed=seed,
        config=config,
    )
    budget.charge(sum(int(row["steps"]) for row in reports.values()))
    return reports


def train_source(
    config_path: Path,
    resume_checkpoint: Path | None = None,
    *,
    max_updates: int | None = None,
    episode_counts: dict[str, int] | None = None,
    device: str | None = None,
    resume_actor_lr_scale: float | None = None,
    actor_end_update: int | None = None,
    run_name: str | None = None,
    wandb_mode: str | None = None,
) -> Path:
    """Train a project pole policy with the configured initialization.

    ``max_updates`` caps this invocation; ``actor_end_update`` explicitly
    extends an Actor resume without changing the registered source recipe.
    """
    config_path = Path(config_path).resolve()
    if run_name is not None and re.fullmatch(r"\w[\w.-]{0,95}", run_name) is None:
        raise ValueError("Run name must be 1..96 letters, digits, underscores, dots or hyphens; start with a letter, digit or underscore")
    if resume_checkpoint is None:
        _resume_actor_lr_scale(None, resume_actor_lr_scale)
        if actor_end_update is not None:
            raise ValueError("Actor budget extension requires an Actor-stage resume checkpoint")
    report = preflight(config_path)
    if not report["training_ready"]:
        raise ValueError(report["training_blocker"] or "Pole training preflight failed")
    if not report["hardware"]["ready"] and device is None:
        raise RuntimeError(
            "Requested training device failed preflight: "
            + json.dumps(report["hardware"], sort_keys=True)
        )
    config = json.loads(config_path.read_text())
    if max_updates is None and resume_checkpoint is None:
        max_updates = config.get("pilot_updates")
    root = ROOT
    manifest_path = project_path(config["manifest"]).resolve()
    source_manifest_path = project_path(config["source_manifest"]).resolve()
    recipe = resolve_source_recipe(config_path, project_root=root)
    validate_start_sampling(config)
    freeze_in_actor = config.get("freeze_world_during_actor", False)
    if type(freeze_in_actor) is not bool:
        raise ValueError("freeze_world_during_actor must be a boolean")
    configured_reward_tuning(config)
    resume_payload, completed_updates = None, 0
    if resume_checkpoint is not None:
        resume_payload, completed_updates = load_resume_checkpoint(
            resume_checkpoint,
            config=config,
            config_path=config_path,
            recipe=recipe,
            manifest_path=manifest_path,
            source_manifest_path=source_manifest_path,
            actor_end_update=actor_end_update,
        )
        if max_updates is not None and max_updates <= completed_updates:
            raise ValueError("max_updates must exceed the resume checkpoint update")
    runtime_recipe = _runtime_recipe(recipe, resume_payload, actor_end_update)
    if max_updates is not None:
        if not 0 < int(max_updates) <= runtime_recipe.total_updates:
            raise ValueError(
                f"max_updates must be in 1..{runtime_recipe.total_updates}, got {max_updates}"
            )
    actor_lr_scale = _resume_actor_lr_scale(resume_payload, resume_actor_lr_scale)
    # The legacy model must be constructed before reseeding to preserve its RNG stream.
    scratch = checkpoint_format(config) == SCRATCH_CHECKPOINT_FORMAT
    loaded = None if scratch else load_source_pole(source_manifest_path, device="cpu")
    device = device or str(config.get("device", "cpu"))
    seed = int(config.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; pass a CPU device explicitly")
        torch.cuda.manual_seed_all(seed)
        torch.cuda.set_device(device)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

    if loaded is None:
        loaded = random_source_pole(source_manifest_path, bounded_actions=config.get("bounded_actions", False))
    robot = loaded.robot.to(device)
    actor = loaded.actor.to(device)
    arm_settings = configure_arm_actor(actor, robot, config)
    world = loaded.world_model.to(device)
    critic = loaded.critic.to(device)
    training_cases, evaluation_cases, all_cases = load_training_cases(
        config, manifest_path=manifest_path
    )
    output_root = (root / config["output_root"]).resolve()
    run_dir = output_root / (run_name if run_name is not None else time.strftime("run-%Y%m%d-%H%M%S"))
    suffix = 0
    while run_name is None and run_dir.exists():
        suffix += 1
        run_dir = output_root / f"{time.strftime('run-%Y%m%d-%H%M%S')}-{suffix}"
    run_dir.mkdir(parents=True, exist_ok=False)
    tracker = None
    try:
        if wandb_mode:
            import wandb
            tracker = wandb.init(project=os.environ.get("WANDB_PROJECT", "q1-pole-weaving"),
                                 name=run_dir.name, dir=str(run_dir), mode=wandb_mode, save_code=False,
                                 config={"seed": seed, f"{recipe.stages[0].name}_updates": recipe.stages[0].updates,
                                         "actor_updates": recipe.actor_updates,
                                         "freeze_world_during_actor": config.get("freeze_world_during_actor", False),
                                         "continue_after_push": arm_settings["continue_after_push"]})
        def prepare_motions(cases):
            paths = [write_vendor_motion(case, run_dir / "references" / f"{case.case_id}.npz")
                     for case in cases]
            library = PoleMotions(robot, cases, paths, device=device)
            library.prepare()
            return library

        motion_cases = training_cases if scratch else all_cases
        motions = prepare_motions(motion_cases)
        clip_by_case = {case.case_id: index for index, case in enumerate(motion_cases)}

        algorithm = SourcePoleSuperMimic(
            robot,
            motions,
            world,
            actor,
            critic,
            learning_rate=recipe.model_optimizer.learning_rate,
            horizon=recipe.imagination_horizon,
            reward_tuning=configured_reward_tuning(config),
            clean_policy_actions=recipe.clean_policy_actions,
            normalize_policy_objective=True,
            normalize_model_objective=True,
            fuse_model_loss=False,
            cache_reference_heads=False,
            cache_goals=False,
        )
        _make_optimizers(algorithm, recipe)

        best_score = float("inf")
        patience = 0
        arm_state = {"best_score": float("inf"), "guard": {}}
        if resume_payload is not None:
            actor.load_state_dict(resume_payload["actor"], strict=True)
            world.load_state_dict(resume_payload["model"], strict=True)
            critic.load_state_dict(resume_payload["critic"], strict=True)
            algorithm.model_optimizer.load_state_dict(resume_payload["model_optimizer"])
            algorithm.actor_optimizer.load_state_dict(resume_payload["actor_optimizer"])
            algorithm.critic_optimizer.load_state_dict(resume_payload["critic_optimizer"])
            best_score = float(resume_payload.get("best_score", float("inf")))
            patience = _resume_actor_patience(resume_payload)
            arm_state = resume_payload.get("arm_experiment_state") or arm_state

        identity = _checkpoint_identity(
            config=config,
            config_path=config_path,
            recipe=recipe,
            loaded=loaded,
            manifest_path=manifest_path,
            training=training_cases,
            evaluation=evaluation_cases,
            seed=seed,
            device=device,
            resume_checkpoint=resume_checkpoint,
        )
        identity["resumed_from_update"] = completed_updates
        identity["actor_learning_rate_scale"] = actor_lr_scale
        identity["effective_actor_base_learning_rate"] = recipe.actor_optimizer.learning_rate * actor_lr_scale
        identity["requested_max_updates"] = max_updates
        identity["actor_end_update"] = runtime_recipe.total_updates
        identity["run_name"] = run_dir.name
        identity["actor_replay_batches"] = 2
        identity["actor_start_sampling"] = validate_start_sampling(config)
        identity["patience_scope"] = "actor"
        identity["initial_actor_patience"] = patience
        identity["legacy_patience_reset"] = bool(
            resume_payload is not None and resume_payload["identity"].get("patience_scope") is None
        )
        atomic_json(run_dir / "identity.json", identity)
        (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

        budget = TrainingBudget(int(config.get("max_environment_steps", 2_000_000)))
        fixed_cases = training_cases if scratch else evaluation_cases_for(config, all_cases)
        selection_config = {**config, "evaluation_case_ids": []} if scratch else config
        evaluation_seed = seed if scratch else seed + 30000
        if scratch:
            if resume_payload is None:
                baseline = _evaluate(actor, robot, motions, fixed_cases, run_dir, seed=evaluation_seed,
                                     device=device, budget=budget, config=config)
                identity["initial_evaluation"] = baseline
                identity["environment_steps"] = budget.steps
                initial = checkpoint_payload(algorithm=algorithm, recipe=recipe, config=config,
                                             identity=identity, update=0, stage=recipe.stages[0],
                                             best_score=best_score, patience=0, evaluation=baseline)
                atomic_save(initial, run_dir / "checkpoint-000000.pt")
            else:
                identity["initial_evaluation"] = resume_payload["identity"]["initial_evaluation"]
                budget.steps = resume_payload["identity"]["environment_steps"]
            atomic_json(run_dir / "baseline.json", identity["initial_evaluation"])
            atomic_json(run_dir / "identity.json", identity)
        bounded = config.get("bounded_actions", False)
        mix_starts = config.get("startup_sampling", False)
        if bounded and resume_payload is not None:
            identity["last_startup_probe"] = resume_payload["identity"].get("last_startup_probe")
        counts = _episode_counts(config, training_cases)
        if episode_counts:
            counts.update({case_id: int(value) for case_id, value in episode_counts.items()})
        action_noise = float(config.get("action_noise", 0.0))
        next_update = completed_updates + 1
        current_stage = runtime_recipe.stage_for_update(
            min(next_update, runtime_recipe.total_updates)
        )
        if current_stage.freeze_pole_input_columns:
            freeze_pole_input_columns(actor)

        def collect(stage: SourceStage, update: int, collection_seed: int) -> list[SourceEpisode]:
            cases = training_cases
            if scratch and stage.name == "gait":
                cases = [case for case in cases if case.split == "retention"]
            attempts = 3 if scratch else 1
            for attempt in range(attempts):
                batch = _collect_episodes(
                    actor, robot, motions, cases, run_dir, stage=stage,
                    seed=collection_seed + 100000 * attempt,
                    device=device, episode_counts=counts, action_noise=action_noise,
                    budget=budget, config=config, collection_update=update,
                )
                if mix_starts:
                    # A later (11th or subsequent) real decision needs ten uninterrupted observations.
                    if not any(_has_policy_window(episode, skip_first=True) for episode in batch):
                        continue
                if not scratch or any(_has_policy_window(episode) for episode in batch):
                    return batch
            raise RuntimeError(f"Update {update}: no uninterrupted 10-step replay window "
                               f"after {attempts} collections; see collection.jsonl")

        def build_replay(batch):
            buffer = make_source_replay(batch, robot, clip_by_case, device=device)
            sampler = StartupPolicySampler(buffer, batch, mix_starts) if bounded else None
            return buffer, sampler

        episodes = collect(current_stage, next_update, seed + 1000 + completed_updates)
        replay, startup_sampler = build_replay(episodes)
        early_samples = 0
        policy_samples = 0
        if resume_payload is not None and current_stage.actor_updates_enabled and arm_settings["continue_after_push"]:
            # Compare the actual initial replay across paired recovery continuations.
            checksum = hashlib.sha256()
            for name, value in replay.state_dict().items():
                if isinstance(value, torch.Tensor):
                    checksum.update(name.encode())
                    checksum.update(value.contiguous().numpy().tobytes())
            (run_dir / "initial-replay.sha256").write_text(checksum.hexdigest() + "\n")
        episode_batches = [(next_update, episodes)]
        collection_steps = sum(episode.steps for episode in episodes)
        last_collection_update = next_update
        sampled_model_windows = torch.zeros(len(all_cases), dtype=torch.long, device=device)
        sampled_policy_windows = torch.zeros_like(sampled_model_windows)
        stop_reason = None
        metrics_path = run_dir / "metrics.jsonl"
        limit = runtime_recipe.total_updates if max_updates is None else int(max_updates)
        evaluation_interval = max(1, int(config.get("evaluation_interval", 25)))
        collection_interval = config.get("actor_collection_interval", 25)
        checkpoint_interval = config.get("actor_checkpoint_interval", 50)
        last_update = completed_updates
        last_saved_update = None
        for update in range(next_update, limit + 1):
            stage = runtime_recipe.stage_for_update(update)
            if stage.name != current_stage.name:
                current_stage = stage
                if stage.actor_updates_enabled:
                    patience = 0
                if stage.freeze_pole_input_columns:
                    freeze_pole_input_columns(actor)
            if update != next_update and (
                stage.start_update == update
                or (stage.actor_updates_enabled
                    and (update - stage.start_update) % collection_interval == 0)
            ):
                new_episodes = collect(stage, update, seed + 1000 + update)
                # Actor batches are bounded; never carry deterministic warmup data across stages.
                if stage.actor_updates_enabled and update != stage.start_update:
                    episode_batches = episode_batches[-1:] + [(update, new_episodes)]
                else:
                    episode_batches = [(update, new_episodes)]
                episodes = [episode for _, batch in episode_batches for episode in batch]
                replay, startup_sampler = build_replay(episodes)
                collection_steps += sum(episode.steps for episode in new_episodes)
                last_collection_update = update
            save_snapshot = stage.actor_updates_enabled and (
                (update - stage.start_update + 1) % checkpoint_interval == 0
                or update == stage.end_update or update == limit
            )
            if freeze_in_actor and stage.name == "warmup" and update == stage.end_update:
                save_snapshot = True
            world_frozen = freeze_in_actor and stage.actor_updates_enabled
            should_evaluate = (
                update % evaluation_interval == 0 or update == runtime_recipe.total_updates
                or update == limit or stage.end_update == update
            )
            rates = recipe.optimizer_rates(update - 1)
            if world_frozen:
                rates["model"] = 0.0
            rates["actor"] *= actor_lr_scale
            for name, rate in rates.items():
                for group in getattr(algorithm, f"{name}_optimizer").param_groups:
                    group["lr"] = rate
            metrics: dict[str, float] = {}
            for _ in range(recipe.model_batches):
                batch = replay.sample(
                    recipe.model_batch_size,
                    window=8,
                    history=1,
                )
                sampled_model_windows += torch.bincount(batch.clips, minlength=len(all_cases))
                metrics.update(algorithm.measure_frozen_model(batch) if world_frozen else algorithm.fit_model(batch))
            if startup_sampler is None:
                policy_batch = replay.sample(recipe.policy_batch_size, window=1, history=SOURCE_HISTORY_FRAMES)
            else:
                policy_batch, early = startup_sampler.sample(recipe.policy_batch_size)
                early_samples += early
                policy_samples += recipe.policy_batch_size
                metrics["startup_policy_fraction"] = early_samples / policy_samples
                metrics["startup_policy_samples"] = early_samples
                metrics["available_policy_windows_by_case"] = startup_sampler.windows_by_case
            sampled_policy_windows += torch.bincount(policy_batch.clips, minlength=len(all_cases))
            metrics.update(
                algorithm.improve_policy(
                    policy_batch,
                    recipe.critic_epochs,
                    recipe.critic_minibatches,
                    update_actor=stage.actor_updates_enabled,
                    log_reward_terms=should_evaluate or save_snapshot,
                )
            )
            if arm_settings["arm_swing_guard"] and any(
                isinstance(value, (float, int)) and not math.isfinite(value)
                for value in metrics.values()
            ):
                raise FloatingPointError(f"Non-finite training metric at update {update}")
            last_update = update
            metrics.update(
                {
                    "update": update,
                    "stage": stage.name,
                    "actor_updates_enabled": stage.actor_updates_enabled,
                    "world_frozen": world_frozen,
                    "randomize": stage.randomize,
                    "model_learning_rate": rates["model"],
                    "actor_learning_rate": rates["actor"],
                    "actor_learning_rate_scale": actor_lr_scale,
                    "critic_learning_rate": rates["critic"],
                    "environment_steps": budget.steps,
                    "collection_environment_steps": collection_steps,
                    "replay_transitions": sum(episode.steps for episode in episodes),
                    "replay_batch_updates": [update for update, _ in episode_batches],
                    "last_collection_update": last_collection_update,
                }
            )
            evaluation = None
            arm_improved = False
            if bounded and update % 100 == 0:
                clip = clip_by_case["nominal-01"]
                probe = probe_starts(actor, robot, motions, motion_cases[clip], clip,
                                     run_dir / "startup-evaluation.xml", device, evaluation_seed, config)
                budget.charge(sum(row["steps"] for row in probe["cases"]))
                previous = identity.get("last_startup_probe") or {}
                probe["update"] = update
                probe["qualified"] = bool(probe["passed"] and previous.get("passed")
                                          and previous["update"] == update - 100)
                identity["last_startup_probe"] = probe
                with (run_dir / "startup-evaluation.jsonl").open("a") as stream:
                    stream.write(json.dumps(probe) + "\n")
            if should_evaluate:
                evaluation = _evaluate(
                    actor,
                    robot,
                    motions,
                    fixed_cases,
                    run_dir,
                    seed=evaluation_seed,
                    device=device,
                    budget=budget,
                    config=config,
                )
                score = evaluation_score(evaluation, selection_config)
                accepted = source_acceptance(evaluation, selection_config)
                if accepted and score < best_score:
                    best_score, patience = score, 0
                elif stage.actor_updates_enabled:
                    patience += 1
                metrics["evaluation"] = evaluation
                metrics["best_score"] = best_score
                metrics["patience"] = patience
                metrics["accepted"] = accepted
                if scratch:
                    steps = ", ".join(f"{name}={row['steps']}" for name, row in evaluation.items())
                    print(f"[{update}/{runtime_recipe.total_updates}] {stage.name} | rollout steps: {steps}", flush=True)
                if arm_settings["arm_swing_guard"]:
                    failed_cases = update_regression_guard(
                        arm_state["guard"], evaluation,
                        actor_stage=stage.actor_updates_enabled,
                    )
                    metrics["arm_regression_cases"] = failed_cases
                    if failed_cases:
                        stop_reason = {"reason": "arm_swing_regression", "update": update,
                                       "cases": failed_cases}
                if (config.get("arm_velocity_weight", 0) or arm_settings["arm_reference_inputs"]
                        or arm_settings["continue_after_push"]):
                    arm_score = arm_selection_score(evaluation)
                    arm_accepted = accepted and all(
                        row["route_completed"] and not row["fall"] and not row["pole_collision"]
                        for row in evaluation.values()
                    )
                    arm_improved = arm_accepted and arm_score < arm_state["best_score"]
                    if arm_improved:
                        arm_state["best_score"] = arm_score
                    metrics["arm_velocity_score"] = arm_score
                    metrics["arm_accepted"] = arm_accepted
                    metrics["best_arm_velocity_score"] = arm_state["best_score"]
            if tracker is not None:
                values = training_scalars(metrics)
                if last_collection_update == update:
                    values["collection/pushes"] = sum(
                        e.result["push_count"] for e in episode_batches[-1][1])
                    values["collection/post_push_steps"] = sum(
                        e.result["post_push_steps"] for e in episode_batches[-1][1])
                tracker.log(values, step=update)
            if should_evaluate or save_snapshot:
                metrics["environment_steps"] = budget.steps
                metrics["replay_case_transitions"] = {
                    case.case_id: sum(e.steps for e in episodes if e.case.case_id == case.case_id)
                    for case in all_cases
                }
                metrics["sampled_model_windows_by_case"] = dict(zip(
                    (case.case_id for case in all_cases), sampled_model_windows.tolist(),
                ))
                metrics["sampled_policy_windows_by_case"] = dict(zip(
                    (case.case_id for case in all_cases), sampled_policy_windows.tolist(),
                ))
                with metrics_path.open("a") as stream:
                    stream.write(json.dumps(metrics, sort_keys=True) + "\n")
                if scratch:
                    identity["environment_steps"] = budget.steps
                payload = checkpoint_payload(
                    algorithm=algorithm,
                    recipe=recipe,
                    config=config,
                    identity=identity,
                    update=update,
                    stage=stage,
                    best_score=best_score,
                    patience=patience,
                    evaluation=evaluation,
                    arm_experiment_state=arm_state,
                )
                atomic_save(payload, run_dir / "latest.pt")
                last_saved_update = update
                if save_snapshot:
                    atomic_save(payload, run_dir / f"checkpoint-{update:06d}.pt")
                if should_evaluate and accepted and score <= best_score:
                    atomic_save(payload, run_dir / "best.pt")
                if arm_improved:
                    atomic_save(payload, run_dir / "best_arm.pt")
                if stop_reason is not None:
                    break
                if (not scratch and should_evaluate and stage.actor_updates_enabled
                        and patience >= int(config.get("success_patience", 100))):
                    stop_reason = {
                        "reason": "success_patience_exhausted",
                        "update": update,
                        "best_score": best_score,
                    }
                    break
            if budget.remaining() <= 0:
                stop_reason = {
                    "reason": "max_environment_steps",
                    "update": update,
                    "environment_steps": budget.steps,
                }
                break
            if max_updates is not None and update >= int(max_updates):
                stop_reason = {
                    "reason": "caller_update_limit",
                    "update": update,
                    "environment_steps": budget.steps,
                }
                break
        if last_update > completed_updates:
            # Always publish the last completed update, even when the final
            # update did not land on an evaluation boundary.
            if last_saved_update != last_update:
                if scratch:
                    identity["environment_steps"] = budget.steps
                payload = checkpoint_payload(
                    algorithm=algorithm,
                    recipe=recipe,
                    config=config,
                    identity=identity,
                    update=last_update,
                    stage=runtime_recipe.stage_for_update(last_update),
                    best_score=best_score,
                    patience=patience,
                    arm_experiment_state=arm_state,
                )
                atomic_save(payload, run_dir / "latest.pt")
        if scratch and last_update == runtime_recipe.total_updates:
            # The saved final policy has already been evaluated on all four training cases.
            held_out = _evaluate(actor, robot, prepare_motions(evaluation_cases), evaluation_cases, run_dir,
                                 seed=evaluation_seed + len(fixed_cases), device=device,
                                 budget=budget, config=config)
            final = {**evaluation, **held_out}
            baseline = identity["initial_evaluation"]
            atomic_json(run_dir / "final-evaluation.json", {
                "checkpoint": f"checkpoint-{last_update:06d}.pt", "update": last_update,
                "seed": evaluation_seed, "case_seeds": {name: evaluation_seed + i for i, name in enumerate(final)},
                "cases": final, "success": source_acceptance(final, config),
                "change_from_update_0": {
                    name: {key: final[name][key] - row[key] for key in ("steps", "root_xy_rmse_m")}
                    for name, row in baseline.items()
                },
            })
        stop_reason = stop_reason or {
            "reason": ("extended_budget_exhausted" if runtime_recipe != recipe else "recipe_exhausted")
            if last_update == runtime_recipe.total_updates else "update_limit",
            "update": last_update,
            "environment_steps": budget.steps,
        }
        atomic_json(run_dir / "stop_reason.json", stop_reason)
        identity.update(
            {
                "completed_updates": last_update,
                "environment_steps": budget.steps,
                "best_checkpoint": str(run_dir / "best.pt")
                if (run_dir / "best.pt").is_file()
                else None,
                "latest_checkpoint": str(run_dir / "latest.pt")
                if (run_dir / "latest.pt").is_file()
                else None,
                "stop_reason": stop_reason,
                **checkpoint_output_hashes(run_dir),
            }
        )
        atomic_json(run_dir / "identity.json", identity)
        return run_dir
    except Exception:
        # Keep the failure visible without publishing a checkpoint or identity
        # that could be mistaken for a completed run.
        atomic_json(
            run_dir / "failure.json",
            {"error": "training failed", "exception": repr(__import__("sys").exc_info()[1])},
        )
        raise
    finally:
        if tracker is not None:
            tracker.finish(exit_code=int(sys.exc_info()[0] is not None))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Source-compatible pole training")
    parser.add_argument("--config", type=Path, default=ROOT / DEFAULT_TRAINING_CONFIG)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--wandb", choices=("offline", "online"), help="Log training scalars to Weights & Biases")
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--actor-end-update", type=int,
                        help="Actor resume only: explicitly extend the global budget beyond the registered recipe")
    parser.add_argument("--run-name", help="Unique output directory name; an existing name is never overwritten")
    parser.add_argument(
        "--resume-actor-lr-scale", type=float,
        help="Actor-stage resume only: scale the registered Actor LR by (0, 1]; defaults to checkpoint scale",
    )
    parser.add_argument("--position-weight", type=float, help="Override the tracking PPO root-position weight")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text())
    if config.get("trainer") == "tracking_ppo":
        if any(v is not None for v in (args.resume_checkpoint, args.actor_end_update, args.resume_actor_lr_scale)):
            parser.error("Tracking PPO checkpoints save actor weights only; use the configured parent for a new run")
        if args.wandb is not None:
            parser.error("--wandb requires the source-training backend")
        profile = resolve_profile(config_path=args.config)
        name = args.run_name if args.run_name is not None else time.strftime("b900-%Y%m%d-%H%M%S")
        if not re.fullmatch(r"\w[\w.-]{0,95}", name):
            parser.error("Invalid run name")
        trainer = project_path(config.get("trainer_snapshot", "experiments/scratch-physics/ppo.py"))
        command = [sys.executable, "-u", str(trainer), "--parent", str(project_path(config["parent"])),
                   "--parent-sha256", config["parent_sha256"], "--output", str(profile.output_root / name)]
        params = dict(config["ppo"])
        if args.position_weight is not None:
            params["position_weight"] = args.position_weight
        for key, value in params.items():
            flag = "--" + key.replace("_", "-")
            if isinstance(value, bool):
                if value:
                    command.append(flag)
            else:
                command.extend([flag, str(value)])
        if args.max_updates is not None:
            command.extend(["--max-updates", str(args.max_updates)])
        if args.preflight_only:
            command.append("--check")
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
        return subprocess.run(command, env=env).returncode
    if "trainer" in config:
        parser.error(f"Unknown training backend: {config['trainer']}")
    if args.position_weight is not None:
        parser.error("--position-weight requires tracking PPO")
    if args.preflight_only:
        try:
            report = preflight(args.config)
        except (FileNotFoundError, ValueError, KeyError, OSError, RuntimeError) as exc:
            print(json.dumps({"preflight": "failed", "error": str(exc)}, indent=2))
            return 2
        print(json.dumps(report, indent=2))
        return 0 if (report["training_ready"] and report["initialization"]["available"]
                     and (report["initialization"].get("mode") != "random" or report["hardware"]["ready"])) else 2
    print(
        train_source(
            args.config,
            args.resume_checkpoint,
            max_updates=args.max_updates,
            resume_actor_lr_scale=args.resume_actor_lr_scale,
            actor_end_update=args.actor_end_update,
            run_name=args.run_name,
            **({"wandb_mode": args.wandb} if args.wandb else {}),
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Load the frozen R90 export by SHA-256 or validate a historical project checkpoint."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from . import COURSE_ROOT, ROOT, project_path
from .source import source_robot_xml, verify_source_manifest
from .source_profile import SourcePoleRobot
from .source_recipe import resolve_source_recipe
from q1_supermimic.profiles import SOURCE_CHECKPOINT_FORMAT, SCRATCH_CHECKPOINT_FORMAT
from .source_training import validate_scratch_lineage
from .models import build_source_models
from .physics_student import TrackingResidualActor
from .arm_swing import arm_swing_settings, configure_arm_actor

DEFAULT_CHECKPOINT = COURSE_ROOT / "policies/r90/policy.pt"
SOURCE_ACTOR_PARITY_TOLERANCE = 1e-6


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_pole_actor(
    checkpoint_path: Path,
    device: str = "cpu",
    *,
    config_path: Path = COURSE_ROOT / "pole_task/config.json",
) -> tuple[torch.nn.Module, dict]:
    """Load a source-profile actor from a project-trained pole checkpoint."""
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Pole checkpoint not found: {checkpoint_path}")
    checkpoint_sha = _sha256(checkpoint_path)
    release = json.loads(DEFAULT_CHECKPOINT.with_name("identity.json").read_text())
    if checkpoint_sha == release["checkpoint_sha256"]:
        actor = torch.jit.load(str(checkpoint_path), map_location=device).eval()
        return actor, {**release, "checkpoint_path": str(checkpoint_path)}
    if checkpoint_path == DEFAULT_CHECKPOINT.resolve():
        raise ValueError("R90 checkpoint SHA-256 differs from its release identity")
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict):
        raise ValueError("Pole checkpoint must be a mapping")
    checkpoint_format = saved.get("format")
    if checkpoint_format == "primebot_supermimic_soccer_v1":
        raise ValueError(
            "Soccer checkpoint cannot drive pole playback; a project-trained "
            "pole-profile checkpoint is required"
        )
    if checkpoint_format is None and {"config", "identity", "iteration"} <= set(saved):
        raise ValueError(
            "Source task 7.7 checkpoint is a reference artifact, never a pole "
            "playback fallback; train the project pole profile first"
        )
    if checkpoint_format not in (SOURCE_CHECKPOINT_FORMAT, SCRATCH_CHECKPOINT_FORMAT):
        raise ValueError(
            f"Checkpoint format {checkpoint_format!r} is not a project-trained "
            f"pole policy ({SOURCE_CHECKPOINT_FORMAT!r})"
        )
    identity = saved.get("identity")
    if not isinstance(identity, dict):
        raise ValueError("Pole checkpoint is missing its identity")
    if identity.get("profile") != "pole-weaving":
        raise ValueError(
            f"Pole checkpoint profile {identity.get('profile')!r} is not pole-weaving"
        )
    if identity.get("source_final_checkpoint_loaded") is not False:
        raise ValueError(
            "Pole checkpoint lineage does not prove the source final actor was never loaded"
        )

    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    root = ROOT
    source_manifest_path = project_path(config["source_manifest"]).resolve()
    report = verify_source_manifest(source_manifest_path, purpose="runtime")
    manifest = json.loads(source_manifest_path.read_text())
    if checkpoint_format == SCRATCH_CHECKPOINT_FORMAT:
        validate_scratch_lineage(identity, saved.get("config", {}))
    else:
        recipe = resolve_source_recipe(config_path, project_root=root, purpose="runtime")
        if identity.get("source_warmup_checkpoint_sha256") != recipe.warmup_checkpoint_sha256:
            raise ValueError("Pole checkpoint was initialized from a different source warmup")
        if identity.get("source_final_checkpoint_sha256") != recipe.final_checkpoint_sha256:
            raise ValueError("Pole checkpoint records a different source final reference")
    if identity.get("source_revision") != manifest["source_revision"]:
        raise ValueError("Pole checkpoint source revision differs from the registered target")
    if identity.get("robot_xml_sha256") != manifest["robot_contract"]["xml_sha256"]:
        raise ValueError("Pole checkpoint robot XML identity differs from the source contract")
    data_manifest = project_path(config["manifest"]).resolve()
    if identity.get("data_manifest_sha256") != _sha256(data_manifest):
        raise ValueError("Pole checkpoint was trained on a different paired data manifest")

    robot_xml = source_robot_xml(source_manifest_path)
    robot = SourcePoleRobot(robot_xml)
    saved_config = saved.get("config", {})
    architecture = saved_config.get("student_architecture", "source")
    if architecture == "tracking_residual_v1" and checkpoint_format == SCRATCH_CHECKPOINT_FORMAT:
        actor = TrackingResidualActor(goal_velocity=saved_config.get("use_goal_overlap_velocity", False))
        if "torso_feedback" in saved_config:
            actor.enable_torso_feedback(*saved_config["torso_feedback"])
        if "hip_preview_gain" in saved_config:
            actor.enable_hip_preview(saved_config["hip_preview_gain"], saved_config.get("hip_preview_radius"),
                                     saved_config.get("hip_preview_horizon"))
        if "hip_roll_mix" in saved_config:
            actor.enable_hip_roll_smoothing(saved_config["hip_roll_mix"], saved_config.get("hip_roll_left_lead"))
        if "pelvis_counterroll_gain" in saved_config:
            actor.enable_pelvis_counterroll(saved_config["pelvis_counterroll_gain"])
        if "contralateral_gain" in saved_config:
            actor.enable_contralateral_feedback(saved_config["contralateral_gain"],
                                                saved_config.get("contralateral_mode", "position"))
        if saved_config.get("standardize_tracking_inputs"):
            actor.enable_standardization()
    elif architecture == "source":
        actor, _, _ = build_source_models(robot)
        if identity.get("arm_swing", arm_swing_settings()) != arm_swing_settings(saved_config):
            raise ValueError("Pole checkpoint arm-swing identity differs from its configuration")
        if saved_config.get("bounded_actions"):
            actor.enable_bounded_actions()
        configure_arm_actor(actor, robot, saved_config)
    else:
        raise ValueError(f"Unsupported pole actor architecture {architecture!r}")
    try:
        actor.load_state_dict(saved["actor"], strict=True)
    except (KeyError, RuntimeError) as exc:
        raise ValueError(
            "Pole checkpoint actor state differs from the source profile contract"
        ) from exc
    if architecture == "source" and actor.decoder[-1].out_features != 22:
        raise ValueError("Pole checkpoint action dimension is not 22")
    actor.to(device).eval()
    provenance = dict(identity)
    provenance.update(
        {
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_format": checkpoint_format,
            "source_manifest": str(source_manifest_path),
            "source_verified_artifacts": report["verified_artifacts"],
        }
    )
    if checkpoint_format == SOURCE_CHECKPOINT_FORMAT:
        provenance["source_actor_parity_tolerance"] = SOURCE_ACTOR_PARITY_TOLERANCE
    return actor, provenance


__all__ = ["load_pole_actor"]

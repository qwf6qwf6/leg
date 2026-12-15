"""Checkpoint-to-model compatibility checks for profile-driven tasks.

The RSL-RL checkpoint format itself has no robot metadata.  Every training run
dumps ``params/env.yaml`` next to the run's checkpoints, including the active
``profile_id`` and ``model_fingerprint``.  This module uses that run metadata
to stop a checkpoint trained for one model from being silently loaded into a
task for a different model.

Legacy SCUT tasks are deliberately left unguarded here.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

from .profile import RobotProfile
from .registry import discover_profiles


class CheckpointModelMismatch(RuntimeError):
    """Raised when a checkpoint does not belong to the selected robot model."""


class _EnvYamlLoader(yaml.SafeLoader):
    """Safe loader that understands Isaac Lab's ``!!python/tuple`` dumps."""


def _python_tuple(loader: _EnvYamlLoader, node: yaml.Node) -> tuple:
    return tuple(loader.construct_sequence(node))


_EnvYamlLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    _python_tuple,
)


def profile_for_task_id(task_id: str) -> RobotProfile | None:
    """Return the profile that owns a generated task id, if any."""
    for profile in discover_profiles():
        if task_id in {
            f"{profile.task_prefix}-Flat-v0",
            f"{profile.task_prefix}-Flat-Play-v0",
        }:
            return profile
    return None


def _find_run_env_yaml(checkpoint_path: Path) -> Path | None:
    """Check the checkpoint's own run directory (and one parent for exports)."""
    candidate_roots = [checkpoint_path.parent]
    if checkpoint_path.parent.parent != checkpoint_path.parent:
        candidate_roots.append(checkpoint_path.parent.parent)
    for root in candidate_roots:
        env_yaml = root / "params" / "env.yaml"
        if env_yaml.is_file():
            return env_yaml
    return None


def read_checkpoint_metadata(checkpoint_path: str | os.PathLike[str]) -> dict[str, Any] | None:
    """Read model metadata associated with a checkpoint's training run."""
    path = Path(checkpoint_path).resolve()
    env_yaml = _find_run_env_yaml(path)
    if env_yaml is None:
        return None
    with env_yaml.open("r", encoding="utf-8") as handle:
        data = yaml.load(handle, Loader=_EnvYamlLoader)
    if not isinstance(data, dict):
        return None
    return {
        "env_yaml": str(env_yaml),
        "profile_id": data.get("profile_id"),
        "model_fingerprint": data.get("model_fingerprint"),
        "launch_checkpoint": data.get("launch_checkpoint"),
    }


def validate_checkpoint_for_task(
    task_id: str,
    checkpoint_path: str | os.PathLike[str],
) -> RobotProfile | None:
    """Reject a checkpoint whose run was trained for another model profile.

    Returns the selected profile for managed tasks, or ``None`` for legacy
    tasks (for example SCUT V14), which are not checked here.
    """
    profile = profile_for_task_id(task_id)
    if profile is None:
        return None

    path = Path(checkpoint_path).resolve()
    if not path.is_file():
        raise CheckpointModelMismatch(f"checkpoint not found: {path}")
    metadata = read_checkpoint_metadata(path)
    if metadata is None:
        raise CheckpointModelMismatch(
            f"Cannot verify checkpoint {path}: no params/env.yaml was found in its "
            f"training run directory. Expected profile {profile.profile_id!r} "
            f"(fingerprint {profile.fingerprint[:12]}...). Use a checkpoint from "
            "the training run directory, or retrain for this profile."
        )
    run_profile = metadata.get("profile_id")
    run_fingerprint = metadata.get("model_fingerprint")
    if run_profile != profile.profile_id:
        raise CheckpointModelMismatch(
            f"Checkpoint model mismatch: checkpoint was trained with profile "
            f"{run_profile!r}, but task {task_id!r} uses {profile.profile_id!r}.\n"
            f"  run env.yaml: {metadata['env_yaml']}\n"
            "Select the matching model's task/checkpoint, or retrain for this profile."
        )
    if not run_fingerprint or run_fingerprint != profile.fingerprint:
        raise CheckpointModelMismatch(
            f"Checkpoint model assets changed: checkpoint fingerprint "
            f"{str(run_fingerprint)[:12]}... does not match current profile "
            f"{profile.profile_id!r} fingerprint {profile.fingerprint[:12]}... . "
            "Restore the old model bundle or retrain with the current model.\n"
            f"  run env.yaml: {metadata['env_yaml']}"
        )
    print(
        f"[INFO]: checkpoint model verified: profile={profile.profile_id} "
        f"fingerprint={profile.fingerprint[:12]} run={metadata['env_yaml']}"
    )
    return profile

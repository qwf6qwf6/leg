"""Discovery and loading for versioned robot model bundles."""
from __future__ import annotations

import logging
from pathlib import Path

import yaml

from agent_world import AssetPath

from .profile import ProfileError, RobotProfile, profile_from_manifest

logger = logging.getLogger(__name__)

_PROFILE_ROOT = Path(AssetPath) / "robots"


def profile_root() -> Path:
    return _PROFILE_ROOT


def _manifest_paths(root: Path | None = None) -> list[Path]:
    base = Path(root) if root is not None else _PROFILE_ROOT
    # One directory per robot family and one per version: <family>/<version>/manifest.yaml
    return sorted(base.glob("*/*/manifest.yaml"))


def _load_one(path: Path) -> RobotProfile:
    with path.open("r", encoding="utf-8") as handle:
        manifest = yaml.safe_load(handle)
    if not isinstance(manifest, dict):
        raise ProfileError(f"{path}: manifest root must be a mapping")
    return profile_from_manifest(manifest, path.parent)


def discover_profiles(root: Path | None = None, *, strict: bool = False) -> list[RobotProfile]:
    """Return all valid profiles.

    Broken bundles are skipped with a warning by default so a bad third-party
    model cannot stop the original SCUT tasks from being registered.
    """
    profiles: list[RobotProfile] = []
    seen_ids: set[str] = set()
    seen_prefixes: set[str] = set()
    for path in _manifest_paths(root):
        try:
            profile = _load_one(path)
        except Exception as exc:  # noqa: BLE001 - isolate one broken bundle
            if strict:
                raise
            logger.warning("Skipping invalid robot model bundle %s: %s", path.parent, exc)
            continue
        if profile.profile_id in seen_ids:
            if strict:
                raise ProfileError(f"duplicate profile_id: {profile.profile_id}")
            logger.warning("Skipping duplicate profile_id %s at %s", profile.profile_id, path)
            continue
        if profile.task_prefix in seen_prefixes:
            if strict:
                raise ProfileError(f"duplicate task_prefix: {profile.task_prefix}")
            logger.warning("Skipping duplicate task_prefix %s at %s", profile.task_prefix, path)
            continue
        seen_ids.add(profile.profile_id)
        seen_prefixes.add(profile.task_prefix)
        profiles.append(profile)
    return profiles


def load_profile(profile_id: str, root: Path | None = None) -> RobotProfile:
    """Load the profile with an exact id, or raise :class:`ProfileError`."""
    profiles = discover_profiles(root, strict=False)
    for profile in profiles:
        if profile.profile_id == profile_id:
            return profile
    available = ", ".join(p.profile_id for p in profiles) or "<none>"
    raise ProfileError(f"unknown robot profile {profile_id!r}; available: {available}")

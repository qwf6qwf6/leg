"""Machine-readable robot model profiles and model switching helpers."""

from .profile import (
    ActionJointSpec,
    ActuatorSpec,
    CommandSpec,
    ProfileError,
    RobotProfile,
    SpringSpec,
    profile_from_manifest,
)
from .registry import discover_profiles, load_profile

__all__ = [
    "ActionJointSpec",
    "ActuatorSpec",
    "CommandSpec",
    "ProfileError",
    "RobotProfile",
    "SpringSpec",
    "discover_profiles",
    "load_profile",
    "profile_from_manifest",
]

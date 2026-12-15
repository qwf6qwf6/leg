"""Machine-readable robot model profiles and model switching helpers."""

from .profile import (
    ActionJointSpec,
    ActuatorSpec,
    CommandSpec,
    ProfileError,
    RobotProfile,
)
from .registry import discover_profiles, load_profile

__all__ = [
    "ActionJointSpec",
    "ActuatorSpec",
    "CommandSpec",
    "ProfileError",
    "RobotProfile",
    "discover_profiles",
    "load_profile",
]

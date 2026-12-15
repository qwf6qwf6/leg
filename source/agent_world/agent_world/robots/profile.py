"""Typed view of a robot model bundle.

The manifest is the single source of truth for model-specific values.  The
simulation code must not hard-code joint names, signs, wheel radii or initial
heights for a particular robot; it reads them from a :class:`RobotProfile`.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class ProfileError(RuntimeError):
    """Raised when a model bundle or its manifest is invalid."""


@dataclass(frozen=True)
class ActionJointSpec:
    """One policy-action joint in manifest order."""

    joint: str
    group: str
    sign: float
    default: float
    lower: float | None = None
    upper: float | None = None


@dataclass(frozen=True)
class ActuatorSpec:
    """Actuator parameters for one joint group."""

    stiffness: float
    damping: float
    effort_limit: float
    velocity_limit: float
    armature: float = 0.0


@dataclass(frozen=True)
class SpringSpec:
    """Passive gas-spring force applied to a set of prismatic joints.

    ``mode == "constant"`` means each listed joint receives ``force`` newtons
    continuously.  This mirrors the active model in the new robot's firmware
    (``vmc.c``), where each leg uses a 350 N gas spring.  The force is not a
    policy action and therefore never appears in the action vector.
    """

    joints: tuple[str, ...]
    mode: str
    force: float
    actuator: ActuatorSpec


@dataclass(frozen=True)
class CommandSpec:
    """Command ranges and curriculum schedule for the flat-ground task."""

    vx_range: tuple[float, float]
    wz_range: tuple[float, float]
    height_range: tuple[float, float]
    scale_init: float
    ramp_steps: int


@dataclass(frozen=True)
class RobotProfile:
    """All model-specific data needed by a wheel-legged task."""

    profile_id: str
    task_prefix: str
    display_name: str
    robot_family: str
    version: str
    schema_version: int
    bundle_dir: Path
    urdf_path: Path
    usd_path: Path
    mjcf_path: Path | None
    urdf_sha256: str
    usd_sha256: str
    hip_joints: tuple[ActionJointSpec, ...]
    wheel_joints: tuple[ActionJointSpec, ...]
    hip_actuator: ActuatorSpec
    wheel_actuator: ActuatorSpec
    spring: SpringSpec | None
    observe_base_lin_vel: bool
    observe_base_height: bool
    commands: CommandSpec
    hip_action_scale: float
    wheel_velocity_scale: float
    base_link: str
    wheel_radius: float
    wheel_track: float | None
    stand_height: float | None
    initial_base_height: float
    min_base_height: float
    max_tilt_rad: float
    expected_rigid_bodies: int | None
    expected_runtime_joints: int | None
    expected_usd_joints: int | None
    expected_loop_joints: int | None
    total_mass: float | None
    raw: dict[str, Any]

    @property
    def action_joints(self) -> tuple[ActionJointSpec, ...]:
        return self.hip_joints + self.wheel_joints

    @property
    def action_joint_names(self) -> tuple[str, ...]:
        return tuple(j.joint for j in self.action_joints)

    @property
    def hip_joint_names(self) -> tuple[str, ...]:
        return tuple(j.joint for j in self.hip_joints)

    @property
    def wheel_joint_names(self) -> tuple[str, ...]:
        return tuple(j.joint for j in self.wheel_joints)

    @property
    def spring_joint_names(self) -> tuple[str, ...]:
        return () if self.spring is None else self.spring.joints

    @property
    def action_signs(self) -> tuple[float, ...]:
        return tuple(j.sign for j in self.action_joints)

    @property
    def action_defaults(self) -> tuple[float, ...]:
        return tuple(j.default for j in self.action_joints)

    @property
    def action_dim(self) -> int:
        return len(self.action_joints)

    @property
    def fingerprint(self) -> str:
        """Stable identity for logs and checkpoint compatibility checks."""
        payload = {
            "profile_id": self.profile_id,
            "version": self.version,
            "urdf_sha256": self.urdf_sha256,
            "usd_sha256": self.usd_sha256,
            "action": [
                {
                    "joint": j.joint,
                    "group": j.group,
                    "sign": j.sign,
                    "default": j.default,
                }
                for j in self.action_joints
            ],
        }
        if self.spring is not None:
            # Only include the key when a spring is present so profiles that
            # predate spring support keep their original fingerprint.
            payload["spring"] = {
                "joints": list(self.spring.joints),
                "mode": self.spring.mode,
                "force": self.spring.force,
                "actuator": {
                    "stiffness": self.spring.actuator.stiffness,
                    "damping": self.spring.actuator.damping,
                    "effort_limit": self.spring.actuator.effort_limit,
                    "velocity_limit": self.spring.actuator.velocity_limit,
                    "armature": self.spring.actuator.armature,
                },
            }
        if self.observe_base_lin_vel or self.observe_base_height:
            # Observation layout is part of the policy interface.  Legacy V1
            # profiles keep their original 25-D fingerprint.
            payload["observation"] = {
                "base_lin_vel": self.observe_base_lin_vel,
                "base_height": self.observe_base_height,
            }
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def validate_flat_task_layout(self) -> None:
        """Raise if this bundle cannot be used by the 4-hip + 2-wheel flat task."""
        if self.action_dim != 6 or len(self.hip_joints) != 4 or len(self.wheel_joints) != 2:
            raise ProfileError(
                f"{self.profile_id}: flat task requires 4 hips + 2 wheels, got "
                f"{len(self.hip_joints)} hips + {len(self.wheel_joints)} wheels"
            )
        if any(j.group != "hip" for j in self.hip_joints) or any(
            j.group != "wheel" for j in self.wheel_joints
        ):
            raise ProfileError(f"{self.profile_id}: action group/order is invalid")
        names = self.action_joint_names
        if len(set(names)) != len(names):
            raise ProfileError(f"{self.profile_id}: duplicate action joints {names}")
        if any(j.sign not in (-1.0, 1.0) for j in self.action_joints):
            raise ProfileError(f"{self.profile_id}: action signs must be +1 or -1")
        if self.spring is not None:
            overlap = set(self.spring.joints) & set(names)
            if overlap:
                raise ProfileError(
                    f"{self.profile_id}: spring joints must not be policy actions: {sorted(overlap)}"
                )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require(mapping: dict[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise ProfileError(f"manifest missing {where}.{key}")
    return mapping[key]


def _float_pair(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ProfileError(f"{name} must be a 2-element list")
    lo, hi = float(value[0]), float(value[1])
    if lo > hi:
        raise ProfileError(f"{name} has lower bound > upper bound: {value}")
    return lo, hi


def _action_joint(entry: dict[str, Any], group: str, profile_id: str) -> ActionJointSpec:
    try:
        joint = str(entry["joint"])
        sign = float(_require(entry, "sign", f"action.{group}"))
        default = float(entry.get("default", 0.0))
    except (KeyError, TypeError, ValueError) as exc:
        raise ProfileError(f"{profile_id}: invalid {group} action joint {entry!r}") from exc
    lower = float(entry["lower"]) if entry.get("lower") is not None else None
    upper = float(entry["upper"]) if entry.get("upper") is not None else None
    return ActionJointSpec(
        joint=joint,
        group=group,
        sign=sign,
        default=default,
        lower=lower,
        upper=upper,
    )


def _actuator(entry: dict[str, Any], name: str, profile_id: str) -> ActuatorSpec:
    try:
        spec = ActuatorSpec(
            stiffness=float(entry["stiffness"]),
            damping=float(entry["damping"]),
            effort_limit=float(entry["effort_limit"]),
            velocity_limit=float(entry["velocity_limit"]),
            armature=float(entry.get("armature", 0.0)),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ProfileError(f"{profile_id}: invalid actuator spec {name!r}") from exc
    if spec.effort_limit <= 0 or spec.velocity_limit <= 0:
        raise ProfileError(f"{profile_id}: actuator limits must be positive ({name})")
    return spec


def profile_from_manifest(manifest: dict[str, Any], bundle_dir: Path) -> RobotProfile:
    """Build and validate a profile from a parsed manifest."""
    bundle_dir = bundle_dir.resolve()
    schema = int(manifest.get("schema_version", 0))
    if schema != 1:
        raise ProfileError(f"{bundle_dir}: unsupported schema_version={schema}")
    profile_id = str(_require(manifest, "profile_id", "root"))
    asset = _require(manifest, "asset", "root")
    model = _require(manifest, "model", "root")
    action = _require(manifest, "action", "root")
    actuators = _require(manifest, "actuators", "root")
    commands = _require(manifest, "commands", "root")

    urdf_path = bundle_dir / str(_require(asset, "urdf", "asset"))
    usd_path = bundle_dir / str(_require(asset, "usd", "asset"))
    mjcf_rel = asset.get("mjcf")
    mjcf_path = bundle_dir / str(mjcf_rel) if mjcf_rel else None
    for label, path in (("URDF", urdf_path), ("USD", usd_path)):
        if not path.is_file():
            raise ProfileError(f"{profile_id}: missing {label}: {path}")
    if mjcf_path is not None and not mjcf_path.is_file():
        raise ProfileError(f"{profile_id}: missing MJCF: {mjcf_path}")

    expected_urdf = str(_require(asset, "urdf_sha256", "asset"))
    expected_usd = str(_require(asset, "usd_sha256", "asset"))
    actual_urdf = sha256_file(urdf_path)
    actual_usd = sha256_file(usd_path)
    if actual_urdf != expected_urdf:
        raise ProfileError(
            f"{profile_id}: URDF hash mismatch. Model files changed after USD generation; "
            "regenerate USD and update manifest hashes before training."
        )
    if actual_usd != expected_usd:
        raise ProfileError(
            f"{profile_id}: USD hash mismatch. Update asset.usd_sha256 in the manifest "
            "after intentional regeneration."
        )

    hip_joints = tuple(
        _action_joint(entry, "hip", profile_id) for entry in _require(action, "hip", "action")
    )
    wheel_joints = tuple(
        _action_joint(entry, "wheel", profile_id) for entry in _require(action, "wheel", "action")
    )
    if not hip_joints or not wheel_joints:
        raise ProfileError(f"{profile_id}: action.hip and action.wheel must not be empty")

    spring_entry = manifest.get("spring")
    spring_spec: SpringSpec | None = None
    if spring_entry is not None:
        if not isinstance(spring_entry, dict):
            raise ProfileError(f"{profile_id}: spring must be a mapping")
        spring_joints = tuple(str(j) for j in _require(spring_entry, "joints", "spring"))
        if not spring_joints:
            raise ProfileError(f"{profile_id}: spring.joints must not be empty")
        if len(set(spring_joints)) != len(spring_joints):
            raise ProfileError(f"{profile_id}: duplicate spring joints {spring_joints}")
        spring_mode = str(spring_entry.get("mode", "constant"))
        if spring_mode != "constant":
            raise ProfileError(
                f"{profile_id}: unsupported spring.mode={spring_mode!r}; only 'constant' is implemented"
            )
        spring_force = float(_require(spring_entry, "force", "spring"))
        if spring_force < 0.0:
            raise ProfileError(f"{profile_id}: spring.force must be non-negative")
        spring_actuator = _actuator(
            _require(spring_entry, "actuator", "spring"), "spring", profile_id
        )
        if spring_force > spring_actuator.effort_limit:
            raise ProfileError(
                f"{profile_id}: spring.force={spring_force} exceeds spring actuator "
                f"effort_limit={spring_actuator.effort_limit}"
            )
        spring_spec = SpringSpec(
            joints=spring_joints,
            mode=spring_mode,
            force=spring_force,
            actuator=spring_actuator,
        )

    observation_entry = manifest.get("observation", {})
    if not isinstance(observation_entry, dict):
        raise ProfileError(f"{profile_id}: observation must be a mapping")
    observe_base_lin_vel = bool(observation_entry.get("base_lin_vel", False))
    observe_base_height = bool(observation_entry.get("base_height", False))

    task_prefix = str(_require(manifest, "task_prefix", "root"))
    if not task_prefix:
        raise ProfileError(f"{profile_id}: task_prefix must not be empty")

    spec = RobotProfile(
        profile_id=profile_id,
        task_prefix=task_prefix,
        display_name=str(manifest.get("display_name", profile_id)),
        robot_family=str(manifest.get("robot_family", "")),
        version=str(manifest.get("version", "")),
        schema_version=schema,
        bundle_dir=bundle_dir,
        urdf_path=urdf_path,
        usd_path=usd_path,
        mjcf_path=mjcf_path,
        urdf_sha256=actual_urdf,
        usd_sha256=actual_usd,
        hip_joints=hip_joints,
        wheel_joints=wheel_joints,
        hip_actuator=_actuator(_require(actuators, "hip", "actuators"), "hip", profile_id),
        wheel_actuator=_actuator(_require(actuators, "wheel", "actuators"), "wheel", profile_id),
        spring=spring_spec,
        observe_base_lin_vel=observe_base_lin_vel,
        observe_base_height=observe_base_height,
        commands=CommandSpec(
            vx_range=_float_pair(_require(commands, "vx_range", "commands"), "vx_range"),
            wz_range=_float_pair(_require(commands, "wz_range", "commands"), "wz_range"),
            height_range=_float_pair(
                _require(commands, "height_range", "commands"), "height_range"
            ),
            scale_init=float(_require(commands, "scale_init", "commands")),
            ramp_steps=int(_require(commands, "ramp_steps", "commands")),
        ),
        hip_action_scale=float(_require(action, "hip_action_scale", "action")),
        wheel_velocity_scale=float(_require(action, "wheel_velocity_scale", "action")),
        base_link=str(model.get("base_link", "base_link")),
        wheel_radius=float(_require(model, "wheel_radius", "model")),
        wheel_track=float(model["wheel_track"]) if model.get("wheel_track") is not None else None,
        stand_height=float(model["stand_height"]) if model.get("stand_height") is not None else None,
        initial_base_height=float(
            model.get("initial_base_height", model.get("stand_height", 0.24))
        ),
        min_base_height=float(model.get("min_base_height", 0.10)),
        max_tilt_rad=float(model.get("max_tilt_rad", 0.6)),
        expected_rigid_bodies=_optional_int(model.get("expected_rigid_bodies")),
        expected_runtime_joints=_optional_int(model.get("expected_runtime_joints")),
        expected_usd_joints=_optional_int(model.get("expected_usd_joints")),
        expected_loop_joints=_optional_int(model.get("expected_loop_joints")),
        total_mass=float(model["total_mass"]) if model.get("total_mass") is not None else None,
        raw=manifest,
    )
    return spec


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)

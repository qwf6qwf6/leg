#!/usr/bin/env python3
"""Static validation of a versioned wheel-legged model bundle.

This runs without launching Isaac Sim.  It verifies the manifest, hashes,
topology, zero-pose closed-chain residuals, wheel collider alignment, masses,
visual mesh references and obvious inertia/COM anomalies.

Run inside the project's Python environment (needs numpy + PyYAML):

    /path/to/isaac51/venv/bin/python tools/modeling/validate_bundle.py \
        --bundle source/agent_world/agent_world/assets/robots/wheel_legged/v1
"""
from __future__ import annotations

import argparse
import math
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "source" / "agent_world"))

from agent_world.robots import profile_from_manifest  # noqa: E402


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.info: list[str] = []

    def fail(self, message: str) -> None:
        self.errors.append(message)

    def warn(self, message: str) -> None:
        self.warnings.append(message)

    def note(self, message: str) -> None:
        self.info.append(message)


def _floats(text: str) -> np.ndarray:
    return np.array([float(v) for v in text.split()], dtype=float)


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    r, p, y = rpy
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def _origin_matrix(origin: ET.Element | None) -> np.ndarray:
    matrix = np.eye(4)
    if origin is None:
        return matrix
    if origin.get("xyz"):
        matrix[:3, 3] = _floats(origin.get("xyz"))
    if origin.get("rpy"):
        matrix[:3, :3] = _rpy_matrix(_floats(origin.get("rpy")))
    return matrix


def _stl_bounds(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError("STL is too small")
    count = struct.unpack("<I", data[80:84])[0]
    if len(data) != 84 + count * 50:
        raise ValueError("only binary STL is supported")
    dtype = np.dtype([("normal", "<3f4"), ("vertices", "<9f4"), ("attr", "<u2")])
    triangles = np.frombuffer(data, dtype=dtype, count=count, offset=84)["vertices"]
    vertices = triangles.reshape(-1, 3)
    return vertices.min(axis=0), vertices.max(axis=0)


def _aabb_outside_distance(com: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    outside = np.maximum(lo - com, 0.0) + np.maximum(com - hi, 0.0)
    return float(np.linalg.norm(outside))


def validate(bundle_dir: Path, strict_warnings: bool = False) -> Report:
    report = Report()
    manifest_path = bundle_dir / "manifest.yaml"
    if not manifest_path.is_file():
        report.fail(f"missing {manifest_path}")
        return report
    with manifest_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    try:
        profile = profile_from_manifest(raw, bundle_dir)
    except Exception as exc:  # noqa: BLE001
        report.fail(f"manifest/profile validation failed: {exc}")
        return report

    report.note(
        f"profile={profile.profile_id} task={profile.task_prefix} "
        f"action={profile.action_dim} (hips={len(profile.hip_joints)}, wheels={len(profile.wheel_joints)})"
    )
    report.note(f"URDF sha256={profile.urdf_sha256}")
    report.note(f"USD  sha256={profile.usd_sha256}")

    tree = ET.parse(profile.urdf_path)
    robot = tree.getroot()
    links = {e.get("name"): e for e in robot.findall("link")}
    joints = {e.get("name"): e for e in robot.findall("joint")}
    loops = robot.findall("loop_joint")

    expected = profile.raw.get("model", {})
    expected_links = expected.get("expected_rigid_bodies")
    expected_usd_joints = expected.get("expected_usd_joints")
    expected_runtime = expected.get("expected_runtime_joints")
    expected_loops = expected.get("expected_loop_joints")
    if expected_links is not None and len(links) != int(expected_links):
        report.fail(f"link count {len(links)} != expected {expected_links}")
    if expected_usd_joints is not None and len(joints) + len(loops) != int(expected_usd_joints):
        report.fail(
            f"USD joint count would be {len(joints) + len(loops)} "
            f"!= expected {expected_usd_joints} (tree + loop)"
        )
    if expected_loops is not None and len(loops) != int(expected_loops):
        report.fail(f"loop joint count {len(loops)} != expected {expected_loops}")
    movable = [j for j in joints.values() if j.get("type") != "fixed"]
    if expected_runtime is not None and len(movable) != int(expected_runtime):
        report.fail(f"runtime movable joint count {len(movable)} != expected {expected_runtime}")
    report.note(f"links={len(links)} tree_joints={len(joints)} loops={len(loops)} movable={len(movable)}")

    # Tree topology and parent/child consistency.
    parent_of: dict[str, str] = {}
    for name, joint in joints.items():
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        if parent not in links or child not in links:
            report.fail(f"joint {name} references unknown link ({parent} -> {child})")
            continue
        if child in parent_of:
            report.fail(f"link {child} has more than one parent joint")
        parent_of[child] = parent
    roots = [l for l in links if l not in parent_of]
    if roots != [profile.base_link]:
        report.fail(f"expected root {profile.base_link!r}, got {roots}")
    for joint_name in profile.action_joint_names:
        joint = joints.get(joint_name)
        if joint is None:
            report.fail(f"action joint {joint_name} not in URDF")
        elif joint.get("type") not in ("revolute", "continuous"):
            report.fail(f"action joint {joint_name} has unsupported type {joint.get('type')}")
        elif joint.find("axis") is None:
            report.fail(f"action joint {joint_name} has no axis")
    for joint_name in profile.action_joint_names:
        joint = joints.get(joint_name)
        if joint is not None and joint.find("axis") is not None:
            axis = _floats(joint.find("axis").get("xyz"))
            axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
            report.note(f"action_joint {joint_name}: axis={np.round(axis, 4)}")
    if profile.spring is not None:
        for joint_name in profile.spring.joints:
            joint = joints.get(joint_name)
            if joint is None:
                report.fail(f"spring joint {joint_name} not in URDF")
            elif joint.get("type") != "prismatic":
                report.fail(
                    f"spring joint {joint_name} must be prismatic, got {joint.get('type')}"
                )
            elif joint.find("axis") is None:
                report.fail(f"spring joint {joint_name} has no axis")
        report.note(
            f"spring joints={list(profile.spring.joints)} "
            f"mode={profile.spring.mode} force={profile.spring.force} N/joint"
        )

    # Mass, mesh references and inertial matrices.
    total_mass = 0.0
    for name, link in links.items():
        inertial = link.find("inertial")
        if inertial is None:
            report.fail(f"link {name} has no inertial")
        else:
            total_mass += float(inertial.find("mass").get("value"))
            data = inertial.find("inertia")
            matrix = np.array(
                [
                    [float(data.get("ixx")), float(data.get("ixy")), float(data.get("ixz"))],
                    [float(data.get("ixy")), float(data.get("iyy")), float(data.get("iyz"))],
                    [float(data.get("ixz")), float(data.get("iyz")), float(data.get("izz"))],
                ]
            )
            eigenvalues = np.linalg.eigvalsh(matrix)
            if not np.all(np.isfinite(eigenvalues)) or eigenvalues.min() <= 0.0:
                report.fail(f"link {name} inertia is not positive definite: {eigenvalues}")
            elif eigenvalues[2] > eigenvalues[0] + eigenvalues[1] + 1e-9:
                report.fail(f"link {name} inertia violates triangle inequality: {eigenvalues}")
        for kind in ("visual", "collision"):
            for element in link.findall(kind):
                geometry = element.find("geometry")
                if geometry is None:
                    continue
                mesh = geometry.find("mesh")
                if mesh is not None:
                    mesh_path = profile.urdf_path.parent / mesh.get("filename")
                    if not mesh_path.is_file():
                        report.fail(f"link {name} {kind} missing mesh: {mesh.get('filename')}")

    if profile.total_mass is not None and abs(total_mass - profile.total_mass) > 2e-3:
        report.fail(f"total mass {total_mass:.6f} != manifest {profile.total_mass:.6f}")
    report.note(f"total mass={total_mass:.4f} kg")

    # Zero-pose forward kinematics for closed loops.  All current link origins
    # are translations; rotations are supported for future exports.
    transforms = {profile.base_link: np.eye(4)}
    for _ in range(len(links)):
        changed = False
        for name, joint in joints.items():
            child = joint.find("child").get("link")
            parent = joint.find("parent").get("link")
            if child in transforms or parent not in transforms:
                continue
            transforms[child] = transforms[parent] @ _origin_matrix(joint.find("origin"))
            changed = True
        if not changed:
            break
    max_loop_residual = 0.0
    for loop in loops:
        a = loop.find("link1")
        b = loop.find("link2")
        if a is None or b is None:
            report.fail(f"loop {loop.get('name')} malformed")
            continue
        pa = (transforms[a.get("link")] @ np.r_[_floats(a.get("xyz")), 1.0])[:3]
        pb = (transforms[b.get("link")] @ np.r_[_floats(b.get("xyz")), 1.0])[:3]
        residual = float(np.linalg.norm(pa - pb))
        max_loop_residual = max(max_loop_residual, residual)
        if residual > 3e-3:
            report.fail(f"loop {loop.get('name')} zero-pose residual {residual:.5f} m > 3 mm")
    report.note(f"max loop zero-pose residual={max_loop_residual:.6f} m")

    # Wheel colliders must be centered on the wheel joint frame (the geometry
    # frame repair exists to guarantee this).
    for side in ("L", "R"):
        link = links.get(f"{side}_wheel")
        if link is None:
            report.fail(f"missing {side}_wheel link")
            continue
        cylinders = []
        for collision in link.findall("collision"):
            geom = collision.find("geometry")
            if geom is None:
                continue
            cylinder = geom.find("cylinder")
            if cylinder is not None:
                cylinders.append((cylinder, collision.find("origin")))
        if not cylinders:
            report.fail(f"{side}_wheel has no cylinder collision")
            continue
        origin = _origin_matrix(cylinders[0][1])[:3, 3]
        radius = float(cylinders[0][0].get("radius"))
        offset = float(np.linalg.norm(origin))
        if offset > 3e-3:
            report.fail(
                f"{side}_wheel collider center is {offset:.4f} m from wheel frame; "
                "geometry frame repair not applied?"
            )
        if abs(radius - profile.wheel_radius) > 1e-3:
            report.fail(
                f"{side}_wheel collider radius {radius:.5f} != manifest wheel_radius "
                f"{profile.wheel_radius:.5f}"
            )
        report.note(f"{side}_wheel collider center offset={offset:.2e} m radius={radius:.5f} m")

    # Visual-bounds sanity: an inertial COM far outside its visual geometry is
    # not provably wrong (hidden motors/bearings exist), but it is a strong
    # signal to check the CAD export before training.
    for name, link in links.items():
        inertial = link.find("inertial")
        if inertial is None:
            continue
        lo = np.full(3, np.inf)
        hi = np.full(3, -np.inf)
        found_mesh = False
        for visual in link.findall("visual"):
            geom = visual.find("geometry")
            if geom is None or geom.find("mesh") is None:
                continue
            mesh_path = profile.urdf_path.parent / geom.find("mesh").get("filename")
            if not mesh_path.is_file():
                continue
            try:
                mesh_lo, mesh_hi = _stl_bounds(mesh_path)
            except Exception as exc:  # noqa: BLE001
                report.warn(f"could not read mesh {mesh_path.name}: {exc}")
                continue
            matrix = _origin_matrix(visual.find("origin"))
            corners = np.array(
                [
                    [x, y, z]
                    for x in (mesh_lo[0], mesh_hi[0])
                    for y in (mesh_lo[1], mesh_hi[1])
                    for z in (mesh_lo[2], mesh_hi[2])
                ]
            )
            world = corners @ matrix[:3, :3].T + matrix[:3, 3]
            lo = np.minimum(lo, world.min(axis=0))
            hi = np.maximum(hi, world.max(axis=0))
            found_mesh = True
        if not found_mesh:
            continue
        com = _origin_matrix(inertial.find("origin"))[:3, 3]
        distance = _aabb_outside_distance(com, lo, hi)
        if distance > 0.10:
            report.warn(
                f"{name}: inertial COM is {distance:.3f} m outside its visual AABB; "
                "inspect the mass-property export (do not assume it is valid)."
            )

    try:
        report.note(f"model fingerprint={profile.fingerprint}")
    except Exception as exc:  # noqa: BLE001
        report.fail(f"fingerprint computation failed: {exc}")

    if strict_warnings:
        for warning in report.warnings:
            report.fail(f"warning promoted to error: {warning}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--strict-warnings", action="store_true")
    args = parser.parse_args()
    report = validate(args.bundle.resolve(), args.strict_warnings)
    print("=" * 72)
    print(f"Model bundle: {args.bundle}")
    for line in report.info:
        print(f"[info] {line}")
    for line in report.warnings:
        print(f"[warn] {line}")
    for line in report.errors:
        print(f"[FAIL] {line}")
    print("=" * 72)
    if report.errors:
        print(f"RESULT: FAIL ({len(report.errors)} errors, {len(report.warnings)} warnings)")
        return 1
    print(f"RESULT: PASS ({len(report.warnings)} warnings)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

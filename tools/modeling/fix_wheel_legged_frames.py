#!/usr/bin/env python3
"""把 wheel_legged 交付资产中的几何从导出帧换算到各 link 的关节坐标系。

背景
----
Windows 侧 2026-12-14 交付的 URDF/MJCF 中，link 的关节原点是重新定过坐标的，
但 visual / collision 几何仍停留在旧导出帧。二者的固定平移差为：

    delta = (0.371560195, 0.0, -0.171893123)  # m

这个值由左右轮 collider 圆柱中心与轮 joint 原点（轮心）反推得到，两侧一致。
不修正时，轮子绕关节转动会整体甩出去，碰撞体也不在轮/腿的实际位置。

本脚本只平移 visual / collision 的 origin（URDF）或 geom 的 pos（MJCF），
不动关节、惯量、网格顶点和闭合约束。脚本可重复执行：如果检测到已经修过，
会跳过，避免重复平移。

用法：
    python tools/modeling/fix_wheel_legged_frames.py \
        --asset-dir source/agent_world/agent_world/assets/wheel_legged
"""
from __future__ import annotations

import argparse
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

DELTA = np.array([0.371560195, 0.0, -0.171893123], dtype=float)
WHEEL_CYLINDERS = ("L_wheel_joint", "R_wheel_joint")


def _fmt(values: np.ndarray) -> str:
    return " ".join(f"{float(v):.9g}" for v in values)


def _parse(values: str) -> np.ndarray:
    return np.array([float(v) for v in values.split()], dtype=float)


def _urdf_wheel_collision_center(root: ET.Element, side: str) -> np.ndarray | None:
    link = root.find(f"link[@name='{side}_wheel']")
    if link is None:
        return None
    for collision in link.findall("collision"):
        geom = collision.find("geometry")
        if geom is None or geom.find("cylinder") is None:
            continue
        origin = collision.find("origin")
        if origin is None or origin.get("xyz") is None:
            continue
        return _parse(origin.get("xyz"))
    return None


def fix_urdf(path: Path) -> bool:
    tree = ET.parse(path)
    root = tree.getroot()
    centers = [_urdf_wheel_collision_center(root, s) for s in ("L", "R")]
    if any(c is None for c in centers):
        raise RuntimeError(f"{path}: 找不到左右轮 collision cylinder")
    offsets = np.vstack(centers)
    if np.allclose(offsets, 0.0, atol=1e-6):
        print(f"[skip] {path.name}: geometry 已在 link 坐标系")
        return False
    if not np.allclose(offsets, offsets[0], atol=1e-6):
        raise RuntimeError(f"{path}: 左右轮 collider 中心不一致: {offsets}")
    if not np.allclose(offsets[0], DELTA, atol=2e-4):
        raise RuntimeError(
            f"{path}: 轮 collider 偏移 {offsets[0]} 与预期 {DELTA} 不符，"
            "拒绝自动修复，请人工检查"
        )

    count = 0
    for link in root.findall("link"):
        for kind in ("visual", "collision"):
            for element in link.findall(kind):
                origin = element.find("origin")
                if origin is None or origin.get("xyz") is None:
                    continue
                origin.set("xyz", _fmt(_parse(origin.get("xyz")) - DELTA))
                count += 1

    ET.indent(root, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)
    print(f"[fixed] {path.name}: 平移了 {count} 个 visual/collision origin")
    return True


def fix_mjcf(path: Path) -> bool:
    tree = ET.parse(path)
    root = tree.getroot()
    wheel_geoms = {}
    for body in root.find("worldbody").iter("body"):
        if body.get("name") in ("L_wheel", "R_wheel"):
            for geom in body.findall("geom"):
                if geom.get("type") == "cylinder":
                    wheel_geoms[body.get("name")] = _parse(geom.get("pos"))
                    break
    if len(wheel_geoms) != 2:
        raise RuntimeError(f"{path}: 找不到左右轮的 cylinder collider")
    centers = np.vstack(list(wheel_geoms.values()))
    if np.allclose(centers, 0.0, atol=1e-6):
        print(f"[skip] {path.name}: geometry 已在 link 坐标系")
        return False
    if not np.allclose(centers, centers[0], atol=1e-6):
        raise RuntimeError(f"{path}: 左右轮 collider 中心不一致: {centers}")
    if not np.allclose(centers[0], DELTA, atol=2e-4):
        raise RuntimeError(f"{path}: 轮 collider 偏移与预期不符，拒绝自动修复")

    count = 0
    for body in root.find("worldbody").iter("body"):
        for geom in body.findall("geom"):
            if geom.get("pos") is None:
                continue
            geom.set("pos", _fmt(_parse(geom.get("pos")) - DELTA))
            count += 1

    tree.write(path, encoding="utf-8", xml_declaration=True)
    print(f"[fixed] {path.name}: 平移了 {count} 个 geom")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--asset-dir",
        type=Path,
        default=Path("source/agent_world/agent_world/assets/robots/wheel_legged/v1"),
        help="包含 wheel_legged.urdf / wheel_legged_mujoco.xml / meshes 的目录",
    )
    args = parser.parse_args()
    asset_dir = args.asset_dir.resolve()
    urdf = asset_dir / "wheel_legged.urdf"
    mjcf = asset_dir / "wheel_legged_mujoco.xml"
    if not urdf.exists():
        raise FileNotFoundError(urdf)
    fix_urdf(urdf)
    if mjcf.exists():
        fix_mjcf(mjcf)


if __name__ == "__main__":
    main()

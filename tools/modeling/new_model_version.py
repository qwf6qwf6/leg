#!/usr/bin/env python3
"""Create a new immutable model bundle version from an existing one.

Example:

    python tools/modeling/new_model_version.py \
        --source source/agent_world/agent_world/assets/robots/wheel_legged/v1 \
        --name v2

This only copies files and renames the manifest's profile/task identifiers.  It
does not change the robot.  Replace the assets, regenerate the USD, run
``update_manifest_hashes.py`` and then ``validate_bundle.py``.
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import yaml


def _replace_manifest_line(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf"(?m)^({re.escape(key)}:\s*).*$")
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise SystemExit(
            f"manifest must contain exactly one top-level {key!r} line, found {len(matches)}"
        )
    return pattern.sub(lambda match: f"{match.group(1)}{value}", text, count=1)


def _existing_ids(robots_root: Path) -> tuple[set[str], set[str]]:
    profile_ids: set[str] = set()
    task_prefixes: set[str] = set()
    for path in sorted(robots_root.glob("*/*/manifest.yaml")):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if isinstance(data, dict):
            if data.get("profile_id"):
                profile_ids.add(str(data["profile_id"]))
            if data.get("task_prefix"):
                task_prefixes.add(str(data["task_prefix"]))
    return profile_ids, task_prefixes


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--name", required=True, help="new bundle directory name, e.g. v2")
    parser.add_argument("--profile-id", default=None)
    parser.add_argument("--task-prefix", default=None)
    parser.add_argument("--display-name", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    source = args.source.resolve()
    if not source.is_dir() or not (source / "manifest.yaml").is_file():
        raise SystemExit(f"not a model bundle directory: {source}")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.name):
        raise SystemExit("--name must be a single safe directory name")
    dest = source.parent / args.name
    if dest.exists():
        raise SystemExit(f"destination already exists: {dest}")

    manifest_path = source / "manifest.yaml"
    manifest_text = manifest_path.read_text(encoding="utf-8")
    manifest = yaml.safe_load(manifest_text)
    old_profile = str(manifest["profile_id"])
    old_task_prefix = str(manifest["task_prefix"])
    old_display = str(manifest.get("display_name", old_profile))

    old_profile_base = re.sub(r"_v\d+$", "", old_profile)
    new_profile = args.profile_id or f"{old_profile_base}_{args.name}"
    version_suffix = args.name[0].upper() + args.name[1:]
    old_task_base = old_task_prefix.rsplit("-", 1)[0]
    new_task_prefix = args.task_prefix or f"{old_task_base}-{version_suffix}"
    new_display = args.display_name or f"{old_display} [{args.name}]"

    profile_ids, task_prefixes = _existing_ids(source.parent.parent)
    if new_profile in profile_ids:
        raise SystemExit(f"profile_id already exists: {new_profile}")
    if new_task_prefix in task_prefixes:
        raise SystemExit(f"task_prefix already exists: {new_task_prefix}")

    print(f"source:       {source}")
    print(f"destination:  {dest}")
    print(f"profile_id:   {old_profile} -> {new_profile}")
    print(f"task_prefix:  {old_task_prefix} -> {new_task_prefix}")
    print(f"version:      {manifest.get('version')} -> {args.name}")
    print(f"display_name: {old_display} -> {new_display}")
    if args.dry_run:
        print("dry run: nothing copied")
        return 0

    shutil.copytree(source, dest)
    new_text = manifest_text
    new_text = _replace_manifest_line(new_text, "profile_id", new_profile)
    new_text = _replace_manifest_line(new_text, "task_prefix", new_task_prefix)
    new_text = _replace_manifest_line(new_text, "version", args.name)
    new_text = _replace_manifest_line(new_text, "display_name", new_display)
    (dest / "manifest.yaml").write_text(new_text, encoding="utf-8")
    print("new bundle created. Next steps:")
    print("  1. replace URDF/meshes and regenerate USD;")
    print(f"  2. python tools/modeling/update_manifest_hashes.py --bundle {dest}")
    print(f"  3. python tools/modeling/validate_bundle.py --bundle {dest}")
    print("  4. run the env smoke test / short training for the new task id.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

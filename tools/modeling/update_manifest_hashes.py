#!/usr/bin/env python3
"""Refresh urdf_sha256 / usd_sha256 in a model bundle manifest.

Run after replacing the URDF or regenerating the USD.  Only the two hash lines
are rewritten; manifest comments and the rest of the file are preserved.
"""
from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import yaml


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _replace_hash(text: str, key: str, value: str) -> tuple[str, str]:
    pattern = re.compile(rf"(?m)^(\s*{re.escape(key)}:\s*)\S+\s*$")
    matches = list(pattern.finditer(text))
    if len(matches) != 1:
        raise SystemExit(
            f"manifest must contain exactly one {key!r} line, found {len(matches)}"
        )
    old = matches[0].group(0).split(":", 1)[1].strip()
    new_text = pattern.sub(lambda match: f"{match.group(1)}{value}", text, count=1)
    return new_text, old


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    manifest_path = bundle / "manifest.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    asset = manifest.get("asset", {})
    urdf_path = bundle / asset["urdf"]
    usd_path = bundle / asset["usd"]
    if not urdf_path.is_file():
        raise SystemExit(f"URDF not found: {urdf_path}")
    if not usd_path.is_file():
        raise SystemExit(f"USD not found: {usd_path}")

    text = manifest_path.read_text(encoding="utf-8")
    text, old_urdf = _replace_hash(text, "urdf_sha256", _sha256(urdf_path))
    text, old_usd = _replace_hash(text, "usd_sha256", _sha256(usd_path))
    new_urdf = _sha256(urdf_path)
    new_usd = _sha256(usd_path)
    manifest_path.write_text(text, encoding="utf-8")
    print(f"URDF {old_urdf[:16]} -> {new_urdf[:16]}")
    print(f"USD  {old_usd[:16]} -> {new_usd[:16]}")
    print(f"updated {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

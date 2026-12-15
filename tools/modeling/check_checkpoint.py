#!/usr/bin/env python3
"""Check whether a checkpoint belongs to a task's current robot profile.

This does not launch Isaac Sim.  Use it before copying/moving checkpoints or
when switching between wheel-legged model versions.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "source" / "agent_world"))

from agent_world.robots.checkpoint import (  # noqa: E402
    CheckpointModelMismatch,
    read_checkpoint_metadata,
    validate_checkpoint_for_task,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()

    metadata = read_checkpoint_metadata(args.checkpoint)
    print(f"checkpoint: {args.checkpoint}")
    print(f"run metadata: {metadata}")
    try:
        profile = validate_checkpoint_for_task(args.task, args.checkpoint)
    except CheckpointModelMismatch as exc:
        print(f"[FAIL] {exc}")
        return 1
    if profile is None:
        print("RESULT: SKIPPED (legacy task without a managed profile)")
    else:
        print(f"RESULT: PASS ({profile.profile_id})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

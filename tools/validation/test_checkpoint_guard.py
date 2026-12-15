#!/usr/bin/env python3
"""Pure-Python tests for the profile checkpoint guard (no Isaac Sim needed)."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "source" / "agent_world"))

from agent_world.robots import load_profile  # noqa: E402
from agent_world.robots.checkpoint import (  # noqa: E402
    CheckpointModelMismatch,
    read_checkpoint_metadata,
    validate_checkpoint_for_task,
)


def _write_meta(run_dir: Path, profile_id: str, fingerprint: str) -> None:
    (run_dir / "params").mkdir(parents=True, exist_ok=True)
    (run_dir / "params" / "env.yaml").write_text(
        f"profile_id: {profile_id}\nmodel_fingerprint: {fingerprint}\n",
        encoding="utf-8",
    )


def main() -> int:
    profile = load_profile("wheel_legged_v1")
    task = f"{profile.task_prefix}-Flat-Play-v0"
    with tempfile.TemporaryDirectory(prefix="wl_guard_test_") as tmp:
        run = Path(tmp) / "run"
        checkpoint = run / "model_1.pt"
        run.mkdir(parents=True)
        checkpoint.write_bytes(b"dummy")

        _write_meta(run, profile.profile_id, profile.fingerprint)
        verified = validate_checkpoint_for_task(task, checkpoint)
        assert verified is not None and verified.profile_id == profile.profile_id
        metadata = read_checkpoint_metadata(checkpoint)
        assert metadata and metadata["profile_id"] == profile.profile_id

        exported = run / "exported" / "policy.pt"
        exported.parent.mkdir()
        exported.write_bytes(b"dummy")
        verified = validate_checkpoint_for_task(task, exported)
        assert verified is not None and verified.profile_id == profile.profile_id

        _write_meta(run, "different_model", profile.fingerprint)
        try:
            validate_checkpoint_for_task(task, checkpoint)
        except CheckpointModelMismatch as exc:
            assert "different_model" in str(exc)
        else:
            raise AssertionError("profile mismatch was not rejected")

        _write_meta(run, profile.profile_id, "0" * 64)
        try:
            validate_checkpoint_for_task(task, checkpoint)
        except CheckpointModelMismatch as exc:
            assert "fingerprint" in str(exc)
        else:
            raise AssertionError("asset/fingerprint mismatch was not rejected")

        (run / "params" / "env.yaml").unlink()
        try:
            validate_checkpoint_for_task(task, checkpoint)
        except CheckpointModelMismatch as exc:
            assert "no params/env.yaml" in str(exc)
        else:
            raise AssertionError("missing metadata was not rejected")

        # Legacy SCUT tasks do not belong to a managed profile and are skipped.
        assert validate_checkpoint_for_task("Robotics-Wheelbipe-V14-Flat-Play-v0", checkpoint) is None

    # V2 changes the dynamics (gas-spring support) without changing URDF/USD,
    # so its fingerprint must differ from V1 and checkpoints must not cross.
    profile_v2 = load_profile("wheel_legged_v2")
    assert profile_v2.fingerprint != profile.fingerprint
    task_v2 = f"{profile_v2.task_prefix}-Flat-Play-v0"
    with tempfile.TemporaryDirectory(prefix="wl_guard_test_v2_") as tmp:
        run = Path(tmp) / "run"
        checkpoint = run / "model_1.pt"
        run.mkdir(parents=True)
        checkpoint.write_bytes(b"dummy")
        _write_meta(run, profile_v2.profile_id, profile_v2.fingerprint)
        verified = validate_checkpoint_for_task(task_v2, checkpoint)
        assert verified is not None and verified.profile_id == profile_v2.profile_id

        _write_meta(run, profile.profile_id, profile.fingerprint)
        try:
            validate_checkpoint_for_task(task_v2, checkpoint)
        except CheckpointModelMismatch:
            pass
        else:
            raise AssertionError("V1 checkpoint was accepted by the V2 task")

        _write_meta(run, profile_v2.profile_id, profile_v2.fingerprint)
        try:
            validate_checkpoint_for_task(task, checkpoint)
        except CheckpointModelMismatch:
            pass
        else:
            raise AssertionError("V2 checkpoint was accepted by the V1 task")

    print("RESULT: PASS (checkpoint guard positive/mismatch/missing/legacy/v1-v2 cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

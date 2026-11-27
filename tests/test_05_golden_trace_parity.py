"""Golden-trace recording and Sim2Sim parity tests."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "artifacts" / "policies"
TRACES = REPO_ROOT / "artifacts" / "golden_traces"

try:
    from g1_sim2sim.contract import compute_projected_gravity
    from g1_sim2sim.parity import (
        default_cmd_vel_schedule,
        record_mjlab_golden_trace,
        verify_sim2sim_parity,
    )
    from g1_sim2sim.train import (
        DEFAULT_VARIANT_NAMES,
        train_or_generate_family,
    )
except ModuleNotFoundError:  # Allow running in-place before the first build.
    sys.path.insert(0, str(REPO_ROOT / "src" / "g1_sim2sim"))
    from g1_sim2sim.contract import compute_projected_gravity
    from g1_sim2sim.parity import (
        default_cmd_vel_schedule,
        record_mjlab_golden_trace,
        verify_sim2sim_parity,
    )
    from g1_sim2sim.train import (
        DEFAULT_VARIANT_NAMES,
        train_or_generate_family,
    )


class _GoldenFixture:
    def __init__(self, tmp_path: Path) -> None:
        checkpoint = train_or_generate_family(
            tmp_path / "checkpoints", seeds=[101], variants=["full_dr"]
        )["full_dr"][0]
        self.trace_path = tmp_path / "full_dr_seed101_trace.npz"
        self.trace = record_mjlab_golden_trace(checkpoint, self.trace_path, seed=101)
        self.report = verify_sim2sim_parity(
            ARTIFACTS / "full_dr_seed101.onnx",
            self.trace_path,
            atol=1e-5,
        )


@pytest.fixture(scope="module")
def golden(tmp_path_factory: pytest.TempPathFactory) -> _GoldenFixture:
    return _GoldenFixture(tmp_path_factory.mktemp("golden_trace"))


# ---------------------------------------------------------------------------
# Test 1
# ---------------------------------------------------------------------------
def test_record_writes_complete_finite_trace(golden: _GoldenFixture) -> None:
    assert golden.trace_path.is_file()
    metadata_path = Path(str(golden.trace_path) + ".json")
    assert metadata_path.is_file()

    with np.load(golden.trace_path, allow_pickle=False) as archive:
        trace = {key: archive[key] for key in archive.files}

    expected_shapes = {
        "obs": (100, 78),
        "action": (100, 23),
        "qpos_pre": (100, 30),
        "qpos_post": (100, 30),
        "qvel_pre": (100, 29),
        "qvel_post": (100, 29),
        "prev_action_pre": (100, 23),
        "applied_torque": (100, 23),
        "pelvis_quat_wxyz": (100, 4),
        "cmd_vel": (100, 3),
    }
    for key, shape in expected_shapes.items():
        assert trace[key].shape == shape, key
        assert np.isfinite(trace[key]).all(), key
    assert not bool(trace["is_fallen"].any())

    expected_schedule = default_cmd_vel_schedule(100)
    np.testing.assert_array_equal(trace["cmd_vel"], expected_schedule)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["variant_name"] == "full_dr"
    assert metadata["seed"] == 101
    assert metadata["num_steps"] == 100
    assert len(metadata["trace_sha256"]) == 64
    assert len(metadata["contract_sha256"]) == 64
    assert (
        metadata["trace_sha256"]
        == hashlib.sha256(golden.trace_path.read_bytes()).hexdigest()
    )


# ---------------------------------------------------------------------------
# Test 2
# ---------------------------------------------------------------------------
def test_teacher_forced_observation_parity(golden: _GoldenFixture) -> None:
    assert golden.report.max_teacher_obs_err < 1e-6


# ---------------------------------------------------------------------------
# Test 3
# ---------------------------------------------------------------------------
def test_teacher_forced_onnx_action_parity(golden: _GoldenFixture) -> None:
    assert golden.report.max_teacher_action_err < 1e-5


# ---------------------------------------------------------------------------
# Test 4
# ---------------------------------------------------------------------------
def test_full_closed_loop_rollout_parity(golden: _GoldenFixture) -> None:
    assert golden.report.passed is True
    assert golden.report.max_rollout_obs_err < 1e-5
    assert golden.report.max_rollout_action_err < 1e-5
    assert golden.report.max_rollout_qpos_err < 1e-5
    assert golden.report.max_rollout_torque_err < 1e-4


# ---------------------------------------------------------------------------
# Test 5
# ---------------------------------------------------------------------------
def test_joint_order_permutation_is_detected(golden: _GoldenFixture) -> None:
    def swap_hip_pitch(action: np.ndarray) -> np.ndarray:
        swapped = np.asarray(action, dtype=np.float32).copy()
        swapped[0], swapped[6] = action[6], action[0]
        return swapped

    report = verify_sim2sim_parity(
        ARTIFACTS / "full_dr_seed101.onnx",
        golden.trace_path,
        atol=1e-5,
        action_transform=swap_hip_pitch,
    )
    assert report.passed is False
    assert report.max_teacher_action_err > 1e-3


# ---------------------------------------------------------------------------
# Test 6
# ---------------------------------------------------------------------------
def test_quaternion_order_mismatch_is_detected(golden: _GoldenFixture) -> None:
    # 90-degree pitch quaternion supplied in [x, y, z, w] order to a [w,x,y,z]
    # helper. This corrupts projected gravity strongly right at step 0.
    swapped_quaternion = np.array(
        [0.0, math.sin(math.pi / 4.0), 0.0, math.cos(math.pi / 4.0)]
    )
    corrupted_gravity = compute_projected_gravity(swapped_quaternion)

    def corrupt_projected_gravity(obs: np.ndarray) -> np.ndarray:
        corrupted = np.asarray(obs, dtype=np.float32).copy()
        corrupted[3:6] = corrupted_gravity
        return corrupted

    report = verify_sim2sim_parity(
        ARTIFACTS / "full_dr_seed101.onnx",
        golden.trace_path,
        atol=1e-5,
        obs_transform=corrupt_projected_gravity,
    )
    assert report.passed is False
    assert report.max_teacher_obs_err > 0.5


# ---------------------------------------------------------------------------
# Test 7
# ---------------------------------------------------------------------------
def test_decimation_mismatch_is_detected(golden: _GoldenFixture) -> None:
    report = verify_sim2sim_parity(
        ARTIFACTS / "full_dr_seed101.onnx",
        golden.trace_path,
        atol=1e-5,
        decimation_override=19,
    )
    assert report.passed is False
    assert report.failure_reason is not None
    assert "rollout" in report.failure_reason


# ---------------------------------------------------------------------------
# Test 8
# ---------------------------------------------------------------------------
def test_family_wide_closed_loop_parity() -> None:
    for variant in DEFAULT_VARIANT_NAMES:
        onnx_path = ARTIFACTS / f"{variant}_seed101.onnx"
        trace_path = TRACES / f"{variant}_seed101_trace.npz"
        assert onnx_path.is_file(), f"missing ONNX artifact: {onnx_path}"
        assert trace_path.is_file(), f"missing trace artifact: {trace_path}"

        report = verify_sim2sim_parity(onnx_path, trace_path, atol=1e-5)
        assert (
            report.passed is True
        ), f"{variant} parity failed: {report.failure_reason}"
        assert report.max_teacher_obs_err < 1e-5
        assert report.max_teacher_action_err < 1e-5
        assert report.max_rollout_obs_err < 1e-5
        assert report.max_rollout_action_err < 1e-5

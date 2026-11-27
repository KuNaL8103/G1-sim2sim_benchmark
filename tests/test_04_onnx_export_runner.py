"""Tests for ONNX export, folded normalizer, metadata, and deterministic runtime."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = REPO_ROOT / "artifacts" / "policies"

try:
    from g1_sim2sim.contract import PolicyMetadataSidecar, load_contract
    from g1_sim2sim.export import export_checkpoint_to_onnx
    from g1_sim2sim.inference import OnnxPolicyRunner
    from g1_sim2sim.sim import G1MujocoSim
    from g1_sim2sim.train import (
        DEFAULT_VARIANT_NAMES,
        load_policy_checkpoint,
        train_or_generate_family,
    )
except ModuleNotFoundError:  # Allow running in-place before the first build.
    sys.path.insert(0, str(REPO_ROOT / "src" / "g1_sim2sim"))
    from g1_sim2sim.contract import PolicyMetadataSidecar, load_contract
    from g1_sim2sim.export import export_checkpoint_to_onnx
    from g1_sim2sim.inference import OnnxPolicyRunner
    from g1_sim2sim.sim import G1MujocoSim
    from g1_sim2sim.train import (
        DEFAULT_VARIANT_NAMES,
        load_policy_checkpoint,
        train_or_generate_family,
    )


def _make_checkpoint(tmp_path: Path, variant: str = "full_dr", seed: int = 101) -> Path:
    return train_or_generate_family(
        tmp_path / "checkpoints", seeds=[seed], variants=[variant]
    )[variant][0]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _export_pair(tmp_path: Path) -> tuple[Path, Path, Path]:
    pt_path = _make_checkpoint(tmp_path)
    onnx_path = tmp_path / "onnx" / "full_dr_seed101.onnx"
    exported, sidecar = export_checkpoint_to_onnx(pt_path, onnx_path)
    return pt_path, exported, sidecar


# ---------------------------------------------------------------------------
# Test 1
# ---------------------------------------------------------------------------
def test_export_writes_valid_onnx_and_sidecar(tmp_path: Path) -> None:
    pt_path, onnx_path, sidecar_path = _export_pair(tmp_path)

    assert pt_path.is_file()
    assert onnx_path.is_file()
    assert sidecar_path.is_file()
    assert sidecar_path.name == "full_dr_seed101.onnx.meta.json"
    onnx.checker.check_model(onnx.load(str(onnx_path)))

    sidecar = PolicyMetadataSidecar.from_json(sidecar_path.read_text(encoding="utf-8"))
    assert sidecar.policy_id == "full_dr_seed101"
    assert sidecar.variant_name == "full_dr"
    assert sidecar.seed == 101
    assert sidecar.engine_origin == "mjlab_mujoco"
    assert len(sidecar.onnx_sha256) == 64
    assert sidecar.onnx_sha256 == _sha256(onnx_path)
    sidecar.validate_against(load_contract())


# ---------------------------------------------------------------------------
# Test 2
# ---------------------------------------------------------------------------
def test_folded_normalizer_matches_manual_normalization(tmp_path: Path) -> None:
    pt_path = _make_checkpoint(tmp_path)
    checkpoint = torch.load(pt_path, map_location="cpu", weights_only=False)
    checkpoint["obs_norm_state_dict"]["mean"] = torch.linspace(-0.5, 0.5, 78)
    checkpoint["obs_norm_state_dict"]["var"] = torch.linspace(0.5, 1.5, 78)
    torch.save(checkpoint, pt_path)

    onnx_path = tmp_path / "onnx" / "nonlinear_norm.onnx"
    exported, _ = export_checkpoint_to_onnx(pt_path, onnx_path)
    runner = OnnxPolicyRunner(exported)

    normalizer, actor, _ = load_policy_checkpoint(pt_path)
    obs = np.random.default_rng(11).normal(0.0, 2.0, (32, 78)).astype(np.float32)
    with torch.no_grad():
        expected = actor(normalizer(torch.from_numpy(obs))).numpy()

    actual = runner.predict(obs)
    assert np.max(np.abs(expected - actual)) < 1e-6


# ---------------------------------------------------------------------------
# Test 3
# ---------------------------------------------------------------------------
def test_pytorch_and_onnx_numerical_parity(tmp_path: Path) -> None:
    pt_path, onnx_path, _ = _export_pair(tmp_path)
    runner = OnnxPolicyRunner(onnx_path)
    normalizer, actor, _ = load_policy_checkpoint(pt_path)

    obs = np.random.default_rng(22).normal(0.0, 1.0, (64, 78)).astype(np.float32)
    with torch.no_grad():
        torch_batch = actor(normalizer(torch.from_numpy(obs))).numpy()

    onnx_batch = runner.predict(obs)
    assert onnx_batch.shape == (64, 23)
    assert np.max(np.abs(torch_batch - onnx_batch)) < 1e-6

    onnx_single = np.stack(
        [runner.predict(obs[index]) for index in range(obs.shape[0])]
    )
    assert onnx_single.shape == (64, 23)
    assert np.max(np.abs(torch_batch - onnx_single)) < 1e-6
    assert np.array_equal(onnx_batch, onnx_single)


# ---------------------------------------------------------------------------
# Test 4
# ---------------------------------------------------------------------------
def test_onnx_runtime_single_thread_determinism(tmp_path: Path) -> None:
    _, onnx_path, _ = _export_pair(tmp_path)
    first = OnnxPolicyRunner(onnx_path)
    second = OnnxPolicyRunner(onnx_path)

    observations = (
        np.random.default_rng(33).normal(0.0, 1.0, (100, 78)).astype(np.float32)
    )
    for observation in observations:
        np.testing.assert_array_equal(
            first.predict(observation), second.predict(observation)
        )


# ---------------------------------------------------------------------------
# Test 5
# ---------------------------------------------------------------------------
def test_runner_rejects_sidecar_hash_and_file_tampering(tmp_path: Path) -> None:
    _, onnx_path, sidecar_path = _export_pair(tmp_path)

    hash_tamper_dir = tmp_path / "hash_tamper"
    hash_tamper_dir.mkdir()
    hash_onnx = hash_tamper_dir / onnx_path.name
    hash_meta = hash_tamper_dir / sidecar_path.name
    shutil.copy2(onnx_path, hash_onnx)
    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    payload["onnx_sha256"] = "0" * 64
    hash_meta.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        OnnxPolicyRunner(hash_onnx)

    file_tamper_dir = tmp_path / "file_tamper"
    file_tamper_dir.mkdir()
    file_onnx = file_tamper_dir / onnx_path.name
    file_meta = file_tamper_dir / sidecar_path.name
    shutil.copy2(onnx_path, file_onnx)
    shutil.copy2(sidecar_path, file_meta)
    with file_onnx.open("ab") as stream:
        stream.write(b"\x00")
    with pytest.raises(ValueError, match="SHA-256"):
        OnnxPolicyRunner(file_onnx)


# ---------------------------------------------------------------------------
# Test 6
# ---------------------------------------------------------------------------
def test_runner_rejects_contract_mismatches(tmp_path: Path) -> None:
    _, onnx_path, sidecar_path = _export_pair(tmp_path)

    joint_dir = tmp_path / "joint_mismatch"
    joint_dir.mkdir()
    joint_onnx = joint_dir / onnx_path.name
    joint_meta = joint_dir / sidecar_path.name
    shutil.copy2(onnx_path, joint_onnx)
    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    payload["joint_names"][0], payload["joint_names"][1] = (
        payload["joint_names"][1],
        payload["joint_names"][0],
    )
    joint_meta.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="joint order"):
        OnnxPolicyRunner(joint_onnx)

    obs_dir = tmp_path / "obs_mismatch"
    obs_dir.mkdir()
    obs_onnx = obs_dir / onnx_path.name
    obs_meta = obs_dir / sidecar_path.name
    shutil.copy2(onnx_path, obs_onnx)
    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    payload["obs_dim"] = 77
    obs_meta.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="obs_dim"):
        OnnxPolicyRunner(obs_onnx)


# ---------------------------------------------------------------------------
# Test 7
# ---------------------------------------------------------------------------
def test_cpu_realtime_inference_budget() -> None:
    onnx_path = ARTIFACTS / "full_dr_seed101.onnx"
    assert onnx_path.is_file(), f"missing artifact: {onnx_path}"
    runner = OnnxPolicyRunner(onnx_path)

    observations = (
        np.random.default_rng(44).normal(0.0, 1.0, (100, 78)).astype(np.float32)
    )
    runner.predict(observations[0])  # warm up the session

    start = time.perf_counter()
    for observation in observations:
        runner.predict(observation)
    elapsed = time.perf_counter() - start
    assert elapsed < 0.050, f"100 inferences took {elapsed * 1e3:.2f} ms"


# ---------------------------------------------------------------------------
# Test 8
# ---------------------------------------------------------------------------
def test_artifact_family_and_onnx_closed_loop_smoke() -> None:
    for variant in DEFAULT_VARIANT_NAMES:
        onnx_path = ARTIFACTS / f"{variant}_seed101.onnx"
        sidecar_path = Path(str(onnx_path) + ".meta.json")
        assert onnx_path.is_file(), f"missing artifact: {onnx_path}"
        assert sidecar_path.is_file(), f"missing artifact: {sidecar_path}"
        OnnxPolicyRunner(onnx_path)

    runner = OnnxPolicyRunner(ARTIFACTS / "full_dr_seed101.onnx")
    sim = G1MujocoSim()
    state = sim.reset(seed=101)
    cmd_vel = np.array([0.4, 0.0, 0.0], dtype=np.float64)
    fallen = False
    for _ in range(100):
        observation = sim.get_observation(cmd_vel)
        action = runner.predict(observation)
        state = sim.step(action)
        fallen = fallen or state.is_fallen
        if state.is_fallen:
            break

    assert not fallen
    assert state.sim_time == pytest.approx(2.0, abs=1e-6)
    assert state.pelvis_pos[0] > 0.03

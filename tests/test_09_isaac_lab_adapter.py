"""Task 9: provenance-aware external Isaac Lab policy adapter tests.

All primary tests use deterministic synthetic ONNX fixtures generated inside the
test session. No external weights, Isaac Sim, Isaac Lab, GPU, GUI, or network
download is required. Synthetic fixture success is never genuine external-policy
transfer evidence.
"""

from __future__ import annotations

import json
import math
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import onnx
import pytest
import yaml
from numpy.typing import NDArray
from onnx import TensorProto, helper, numpy_helper
from pydantic import ValidationError

from g1_sim2sim.adapters import (
    COMPATIBLE_WITH_EXPLICIT_ADAPTER,
    REQUIRES_ROBOT_MODEL_CHANGE,
    REQUIRES_UNSUPPORTED_ACTUATOR_SEMANTICS,
    ExternalPolicyContract,
    IsaacLabPolicyAdapter,
    JointMapping,
    ObservationTermSpec,
    PolicyStepContext,
    build_synthetic_contract,
    canonical_sha256,
    classify_compatibility,
    inspect_onnx_artifact,
    load_external_contract,
    normalize_quaternion_wxyz,
    projected_gravity_for_source,
    quat_multiply_wxyz,
    quat_wxyz_to_matrix,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    quaternion_to_source_frame,
    rotation_vector_to_source,
    run_parity_suite,
    sha256_file,
    validate_onnx_signature,
)
from g1_sim2sim.adapters.contract import (
    ActionContractSpec,
    ActuatorContractSpec,
    FrameTransformSpec,
    InferenceContractSpec,
    JointContractSpec,
    ObservationContractSpec,
    PolicyIdentitySpec,
)
from g1_sim2sim.benchmark import (
    EvaluationProtocol,
    ResultCache,
    SeedLedger,
    SearchConfig,
    TrackingThresholds,
    evaluate_acceptance,
    evaluate_policy_batch,
    find_robustness_radius,
    load_benchmark_config,
)
from g1_sim2sim.contract import (
    assemble_observation,
    compute_projected_gravity,
    load_contract,
)
from g1_sim2sim.disturbances import DisturbanceInjector, load_disturbance_config
from g1_sim2sim.disturbances.episode import run_disturbed_episode
from g1_sim2sim.sim import G1MujocoSim

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Fixtures and independent reference helpers
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class FixtureBundle:
    name: str
    target: Any
    contract: ExternalPolicyContract
    contract_path: Path
    onnx_path: Path
    adapter: IsaacLabPolicyAdapter
    weights: NDArray[np.float32]
    bias: NDArray[np.float32]
    input_dim: int
    output_dim: int


def _write_onnx(
    path: Path,
    weights: NDArray[np.float32],
    bias: NDArray[np.float32],
    *,
    input_name: str = "policy_obs",
    output_name: str = "actions",
) -> None:
    input_dim, output_dim = weights.shape
    x = helper.make_tensor_value_info(
        input_name, TensorProto.FLOAT, [1, input_dim]
    )
    y = helper.make_tensor_value_info(
        output_name, TensorProto.FLOAT, [1, output_dim]
    )
    graph = helper.make_graph(
        [
            helper.make_node("MatMul", [input_name, "W"], ["mm"]),
            helper.make_node("Add", ["mm", "b"], [output_name]),
        ],
        "synthetic_adapter_fixture",
        [x],
        [y],
        initializer=[
            numpy_helper.from_array(weights, "W"),
            numpy_helper.from_array(bias, "b"),
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="g1_sim2sim synthetic adapter fixture",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, path)


def _terms(history: int = 1) -> tuple[ObservationTermSpec, ...]:
    return (
        ObservationTermSpec(
            name="base_ang_vel",
            dim=3,
            frame="body",
            units="rad/s",
            scale=0.2,
            history_length=history,
        ),
        ObservationTermSpec(
            name="projected_gravity",
            dim=3,
            frame="body",
            units="unitless",
            scale=1.0,
            history_length=history,
        ),
        ObservationTermSpec(
            name="velocity_command",
            dim=3,
            frame="command",
            units="m/s,rad/s",
            scale=(1.0, 1.0, 0.5),
            history_length=history,
        ),
        ObservationTermSpec(
            name="joint_pos_rel",
            dim=23,
            frame="joint",
            units="rad",
            scale=1.0,
            history_length=history,
        ),
        ObservationTermSpec(
            name="joint_vel_rel",
            dim=23,
            frame="joint",
            units="rad/s",
            scale=0.1,
            history_length=history,
        ),
        ObservationTermSpec(
            name="prev_action",
            dim=23,
            frame="joint",
            units="normalized_action",
            scale=1.0,
            history_length=history,
        ),
        ObservationTermSpec(
            name="base_lin_vel",
            dim=3,
            frame="body",
            units="m/s",
            scale=1.0,
            history_length=history,
        ),
        ObservationTermSpec(
            name="quaternion",
            dim=4,
            frame="body",
            units="unitless",
            scale=1.0,
            quaternion_convention="xyzw",
            history_length=history,
        ),
        ObservationTermSpec(
            name="gait_phase",
            dim=2,
            frame="gait_clock",
            units="unitless",
            scale=1.0,
            parameters={"period_sec": 0.8},
            history_length=history,
        ),
    )


def _build_fixture(
    directory: Path,
    name: str,
    *,
    reverse: bool,
    nonzero_default: bool,
    weight_scale: float,
    history: int = 1,
    source_scale: float | Sequence[float] = 0.25,
    seed: int = 7,
    input_name: str = "policy_obs",
    output_name: str = "actions",
) -> FixtureBundle:
    directory.mkdir(parents=True, exist_ok=True)
    target = load_contract()
    names = (
        tuple(reversed(target.joint_names))
        if reverse
        else tuple(target.joint_names)
    )
    terms = _terms(history)
    obs_dim = sum(term.dim * term.history_length for term in terms)
    rng = np.random.default_rng(seed)
    weights = (rng.normal(size=(obs_dim, 23)) * weight_scale).astype(np.float32)
    bias = np.zeros(23, dtype=np.float32)
    onnx_path = directory / f"{name}.onnx"
    _write_onnx(
        onnx_path,
        weights,
        bias,
        input_name=input_name,
        output_name=output_name,
    )
    digest = sha256_file(onnx_path)
    if np.isscalar(source_scale):
        scales = tuple(float(source_scale) for _ in names)
    else:
        scales = tuple(float(value) for value in source_scale)
    contract = build_synthetic_contract(
        policy_id=f"synthetic_{name}",
        source_joint_names=names,
        target_joint_names=names,
        target_contract=target,
        observation_terms=terms,
        input_shape=(1, obs_dim),
        output_shape=(1, 23),
        input_name=input_name,
        output_name=output_name,
        source_q_default=(
            tuple(0.02 * index for index in range(23))
            if nonzero_default
            else tuple(0.0 for _ in range(23))
        ),
        source_action_scale=scales,
        seed=seed,
        onnx_sha256=digest,
        history_layout="term_major",
    )
    contract_path = directory / f"{name}.contract.yaml"
    contract_path.write_text(
        yaml.safe_dump(contract.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    adapter = IsaacLabPolicyAdapter(onnx_path, contract_path)
    return FixtureBundle(
        name=name,
        target=target,
        contract=contract,
        contract_path=contract_path,
        onnx_path=onnx_path,
        adapter=adapter,
        weights=weights,
        bias=bias,
        input_dim=obs_dim,
        output_dim=23,
    )


@pytest.fixture(scope="module")
def math_fixture(tmp_path_factory: pytest.TempPathFactory) -> FixtureBundle:
    return _build_fixture(
        tmp_path_factory.mktemp("adapter_math"),
        "math",
        reverse=True,
        nonzero_default=True,
        weight_scale=0.01,
        source_scale=tuple(0.15 + 0.005 * index for index in range(23)),
    )


@pytest.fixture(scope="module")
def stable_fixture(tmp_path_factory: pytest.TempPathFactory) -> FixtureBundle:
    return _build_fixture(
        tmp_path_factory.mktemp("adapter_stable"),
        "stable",
        reverse=False,
        nonzero_default=False,
        weight_scale=0.002,
        source_scale=0.25,
    )


@pytest.fixture(scope="module")
def history_fixture(tmp_path_factory: pytest.TempPathFactory) -> FixtureBundle:
    return _build_fixture(
        tmp_path_factory.mktemp("adapter_history"),
        "history",
        reverse=True,
        nonzero_default=True,
        weight_scale=0.01,
        history=2,
        source_scale=tuple(0.15 + 0.005 * index for index in range(23)),
    )


def _contract_with(
    bundle: FixtureBundle, **updates: Any
) -> ExternalPolicyContract:
    payload = bundle.contract.model_dump(mode="json")
    for key, value in updates.items():
        payload[key] = value
    return ExternalPolicyContract.model_validate(payload)


def _write_contract(path: Path, contract: ExternalPolicyContract) -> Path:
    path.write_text(
        yaml.safe_dump(contract.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    return path


def _context(bundle: FixtureBundle, seed: int = 11) -> PolicyStepContext:
    target = bundle.target
    rng = np.random.default_rng(seed)
    q = rng.uniform(-0.2, 0.2, size=target.num_joints)
    dq = rng.uniform(-1.0, 1.0, size=target.num_joints)
    axis = rng.normal(size=4)
    axis /= np.linalg.norm(axis)
    angle = 0.7
    quat = np.concatenate(
        [[math.cos(angle / 2.0)], math.sin(angle / 2.0) * axis[:3]]
    )
    quat = normalize_quaternion_wxyz(quat)
    cmd = np.array([0.25, -0.05, 0.15])
    obs = assemble_observation(
        np.array([0.12, -0.2, 0.31]),
        compute_projected_gravity(quat),
        cmd,
        q,
        dq,
        np.zeros(target.num_joints, dtype=np.float32),
        contract=target,
    )
    context = PolicyStepContext.from_canonical_observation(obs, cmd_vel=cmd)
    context.joint_pos = q
    context.joint_vel = dq
    context.base_quat_wxyz = quat
    context.base_lin_vel_body = np.array([0.4, 0.05, -0.02])
    context.base_ang_vel_body = np.array([0.12, -0.2, 0.31])
    context.projected_gravity = compute_projected_gravity(quat)
    context.sim_time = 1.23
    context.source_prev_action = rng.uniform(
        -0.1, 0.1, size=bundle.contract.action_dim
    ).astype(np.float32)
    return context


class _IndependentHistory:
    def __init__(self) -> None:
        self.frames: dict[str, list[np.ndarray]] = {}

    def update(
        self, name: str, value: np.ndarray, length: int, initialization: str
    ) -> list[np.ndarray]:
        array = np.asarray(value, dtype=np.float64).reshape(-1)
        if name not in self.frames:
            if initialization == "repeat_first":
                self.frames[name] = [array.copy() for _ in range(length)]
            else:
                self.frames[name] = [
                    np.zeros_like(array) for _ in range(length - 1)
                ] + [array.copy()]
            return [item.copy() for item in self.frames[name]]
        self.frames[name].append(array.copy())
        while len(self.frames[name]) > length:
            self.frames[name].pop(0)
        return [item.copy() for item in self.frames[name]]


def _independent_source_observation(
    bundle: FixtureBundle,
    context: PolicyStepContext,
    *,
    source_prev_action: NDArray[np.float32] | None = None,
    wrong_joint_order: bool = False,
    wrong_ang_vel_scale: float | None = None,
    omit_default_offset: bool = False,
    wrong_quaternion_order: bool = False,
    history: _IndependentHistory | None = None,
    frame_major: bool = False,
) -> NDArray[np.float32]:
    """Independent source-format observation implementation.

    This function intentionally does not call any adapter observation code. It
    uses only the contract YAML values and the raw context.
    """
    contract = bundle.contract
    target = bundle.target
    obs = np.asarray(context.canonical_observation, dtype=np.float64)
    slices = target.observation_slices
    raw: dict[str, np.ndarray] = {}

    ang_scale = (
        0.25 if wrong_ang_vel_scale is None else float(wrong_ang_vel_scale)
    )
    raw["base_ang_vel"] = obs[slices["base_ang_vel"]] / ang_scale
    raw["projected_gravity"] = obs[slices["projected_gravity"]]
    raw["velocity_command"] = obs[slices["cmd_vel"]] / np.array(
        target.observation.cmd_vel_scale
    )
    q_target = (
        obs[slices["dof_pos"]] / target.observation.dof_pos_scale
        + target.q_default
    )
    dq_target = obs[slices["dof_vel"]] / target.observation.dof_vel_scale
    target_index = {
        name: index for index, name in enumerate(target.joint_names)
    }
    source_names = list(contract.robot.source_joint_names)
    if wrong_joint_order:
        source_names = list(reversed(source_names))
    source_positions = np.array(
        [
            q_target[target_index[contract.robot.resolved_target_name(name)]]
            for name in source_names
        ]
    )
    source_velocities = np.array(
        [
            dq_target[target_index[contract.robot.resolved_target_name(name)]]
            for name in source_names
        ]
    )
    signs = np.array(
        [contract.robot.joint_signs.get(name, 1.0) for name in source_names]
    )
    offsets = np.array(
        [
            contract.robot.joint_position_offsets.get(name, 0.0)
            for name in source_names
        ]
    )
    source_positions = (source_positions - offsets) / signs
    source_velocities = source_velocities / signs
    source_default = np.array(
        [
            contract.robot.source_q_default[
                contract.robot.source_joint_names.index(name)
            ]
            for name in source_names
        ]
    )
    if omit_default_offset:
        raw["joint_pos_rel"] = source_positions
    else:
        raw["joint_pos_rel"] = source_positions - source_default
    raw["joint_vel_rel"] = source_velocities
    if source_prev_action is None:
        source_prev_action = np.zeros(
            contract.action_dim, dtype=np.float32
        )
    raw["prev_action"] = np.asarray(
        source_prev_action, dtype=np.float64
    ).reshape(-1)
    raw["base_lin_vel"] = np.asarray(
        context.base_lin_vel_body, dtype=np.float64
    )
    quat = normalize_quaternion_wxyz(context.base_quat_wxyz)
    if wrong_quaternion_order:
        quat_term = quat
    else:
        quat_term = quat_wxyz_to_xyzw(quat)
    raw["quaternion"] = quat_term
    period = float(contract.observations.term("gait_phase").parameters["period_sec"])
    phase = (float(context.sim_time) / period) % 1.0
    raw["gait_phase"] = np.array(
        [math.sin(2 * math.pi * phase), math.cos(2 * math.pi * phase)]
    )

    obs_index_by_name = {
        name: index
        for index, name in enumerate(contract.robot.observation_joint_names)
    }
    pieces_term_major: list[np.ndarray] = []
    pieces_frame_major: dict[int, list[np.ndarray]] = {}
    for term in contract.observations.terms:
        if term.name in ("joint_pos_rel", "joint_vel_rel"):
            value = np.array(
                [
                    raw[term.name][source_names.index(name)]
                    for name in contract.robot.observation_joint_names
                ]
            )
        else:
            value = np.asarray(raw[term.name], dtype=np.float64).reshape(-1)
        scale = np.asarray(term.scale, dtype=np.float64)
        if scale.size == 1:
            scale = np.repeat(scale, term.dim)
        offset = np.asarray(term.offset, dtype=np.float64)
        if offset.size == 1:
            offset = np.repeat(offset, term.dim)
        if term.scale_first:
            value = value * scale
            if term.clip is not None:
                value = np.clip(value, *term.clip)
        else:
            if term.clip is not None:
                value = np.clip(value, *term.clip)
            value = value * scale
        value = value + offset
        frames = (
            history.update(
                term.name, value, term.history_length, term.history_initialization
            )
            if history is not None
            else [value.copy() for _ in range(term.history_length)]
        )
        pieces_term_major.extend(frames)
        for frame_index, frame in enumerate(frames):
            pieces_frame_major.setdefault(frame_index, []).append(frame)
    if frame_major:
        vector = np.concatenate(
            [
                piece
                for frame_index in range(contract.observations.max_history_length)
                for piece in pieces_frame_major.get(frame_index, [])
            ]
        )
    else:
        vector = np.concatenate(pieces_term_major)
    return np.asarray(vector, dtype=np.float32)


def _independent_target_action(
    bundle: FixtureBundle,
    source_action: Sequence[float],
    *,
    action_scale_override: float | None = None,
) -> NDArray[np.float32]:
    contract = bundle.contract
    target = bundle.target
    action = np.asarray(source_action, dtype=np.float64).reshape(-1)
    scales = np.array(
        [
            contract.robot.source_action_scale[
                contract.robot.source_joint_names.index(name)
            ]
            for name in contract.robot.action_joint_names
        ]
    )
    if action_scale_override is not None:
        scales = np.full_like(scales, action_scale_override)
    defaults = np.array(
        [
            contract.robot.source_q_default[
                contract.robot.source_joint_names.index(name)
            ]
            for name in contract.robot.action_joint_names
        ]
    )
    source_positions = defaults + scales * action
    target_positions = target.q_default.copy()
    target_index = {
        name: index for index, name in enumerate(target.joint_names)
    }
    for name, position in zip(contract.robot.action_joint_names, source_positions):
        target_name = contract.robot.resolved_target_name(name)
        if not target_name or target_name not in target_index:
            continue
        source_index = contract.robot.source_joint_names.index(name)
        sign = contract.robot.joint_signs.get(name, 1.0)
        offset = contract.robot.joint_position_offsets.get(name, 0.0)
        target_positions[target_index[target_name]] = sign * position + offset
    return (
        (target_positions - target.q_default) / target.action_scale
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# Test 1: external policy contract validation
# ---------------------------------------------------------------------------
def test_external_policy_contract_validation(
    math_fixture: FixtureBundle, tmp_path: Path
) -> None:
    signature = inspect_onnx_artifact(math_fixture.onnx_path)
    assert signature.input_names == ("policy_obs",)
    assert signature.output_names == ("actions",)
    assert signature.input_shapes == ((1, math_fixture.input_dim),)
    assert signature.output_shapes == ((1, 23),)
    assert validate_onnx_signature(signature, math_fixture.contract) is not None

    # Actual hash mismatch is rejected.
    tampered = _contract_with(
        math_fixture,
        identity={
            **math_fixture.contract.identity.model_dump(mode="json"),
            "onnx_sha256": "0" * 64,
        },
    )
    tampered_path = _write_contract(tmp_path / "tampered.yaml", tampered)
    with pytest.raises(ValueError, match="SHA-256"):
        IsaacLabPolicyAdapter(math_fixture.onnx_path, tampered_path)

    # Duplicate joint names.
    robot_payload = math_fixture.contract.robot.model_dump(mode="json")
    robot_payload["target_joint_names"] = list(
        robot_payload["target_joint_names"]
    )
    robot_payload["target_joint_names"][1] = robot_payload["target_joint_names"][0]
    with pytest.raises(ValidationError):
        JointContractSpec.model_validate(robot_payload)

    # Unknown target joint is classified as a morphology problem.
    unknown_payload = math_fixture.contract.model_dump(mode="json")
    unknown_payload["robot"]["target_joint_names"][0] = "not_a_g1_joint"
    unknown = ExternalPolicyContract.model_validate(unknown_payload)
    assert (
        classify_compatibility(unknown, math_fixture.target).status
        == REQUIRES_ROBOT_MODEL_CHANGE
    )

    # Unsupported observation term.
    with pytest.raises(ValidationError):
        ObservationTermSpec(
            name="height_scan", dim=10, frame="body", units="m"
        )

    # Incompatible action dimension.
    bad_action_payload = math_fixture.contract.model_dump(mode="json")
    bad_action_payload["action"]["action_dim"] = 22
    with pytest.raises(ValidationError):
        ExternalPolicyContract.model_validate(bad_action_payload)

    # Incompatible control period.
    wrong_rate_payload = math_fixture.contract.model_dump(mode="json")
    wrong_rate_payload["inference"]["control_hz"] = 25.0
    wrong_rate = ExternalPolicyContract.model_validate(wrong_rate_payload)
    assert (
        classify_compatibility(wrong_rate, math_fixture.target).status
        == REQUIRES_UNSUPPORTED_ACTUATOR_SEMANTICS
    )

    # Invalid scale.
    with pytest.raises(ValidationError):
        ObservationTermSpec(
            name="base_ang_vel",
            dim=3,
            frame="body",
            units="rad/s",
            scale=0.0,
        )

    # Missing action semantics.
    missing_semantics = math_fixture.contract.model_dump(mode="json")
    del missing_semantics["action"]["semantics"]
    with pytest.raises(ValidationError):
        ExternalPolicyContract.model_validate(missing_semantics)

    # Unsupported morphology (29 actions vs 23 target joints).
    names_29 = list(math_fixture.target.joint_names) + [
        f"extra_joint_{i}" for i in range(6)
    ]
    terms_29 = (
        ObservationTermSpec(
            name="base_ang_vel", dim=3, frame="body", units="rad/s"
        ),
        ObservationTermSpec(
            name="projected_gravity", dim=3, frame="body", units="unitless"
        ),
        ObservationTermSpec(
            name="velocity_command", dim=3, frame="command", units="m/s,rad/s"
        ),
        ObservationTermSpec(
            name="joint_pos_rel", dim=29, frame="joint", units="rad"
        ),
        ObservationTermSpec(
            name="joint_vel_rel", dim=29, frame="joint", units="rad/s"
        ),
        ObservationTermSpec(
            name="prev_action", dim=29, frame="joint", units="action"
        ),
    )
    contract_29 = build_synthetic_contract(
        policy_id="synthetic_29dof",
        source_joint_names=names_29,
        target_joint_names=list(math_fixture.target.joint_names)
        + ["" for _ in range(6)],
        target_contract=math_fixture.target,
        observation_terms=terms_29,
        input_shape=(1, 96),
        output_shape=(1, 29),
        onnx_sha256="0" * 64,
    )
    assert (
        classify_compatibility(contract_29, math_fixture.target).status
        == REQUIRES_ROBOT_MODEL_CHANGE
    )

    # A synthetic fixture cannot silently receive PhysX provenance.
    with pytest.raises(ValidationError):
        PolicyIdentitySpec(
            policy_id="bad",
            policy_source="synthetic://bad",
            policy_provenance="synthetic_adapter_fixture",
            training_framework="isaac_lab",
            training_backend="physx",
            training_task="synthetic_bad",
            source_revision="synthetic",
            onnx_sha256="0" * 64,
            license="none",
        )

    # Signature mismatch.
    wrong_name_payload = math_fixture.contract.model_dump(mode="json")
    wrong_name_payload["inference"]["input_names"] = ["wrong_input"]
    wrong_name = ExternalPolicyContract.model_validate(wrong_name_payload)
    with pytest.raises(ValueError, match="input names"):
        validate_onnx_signature(signature, wrong_name)


# ---------------------------------------------------------------------------
# Test 2: joint mapping correctness
# ---------------------------------------------------------------------------
def test_joint_mapping_correctness(
    math_fixture: FixtureBundle, stable_fixture: FixtureBundle
) -> None:
    mapping = JointMapping.from_contract(
        math_fixture.contract.robot, math_fixture.target
    )
    details = mapping.validate()
    assert details["is_full"] is True
    assert details["is_bijective"] is True
    assert details["bijective_round_trip"] is True
    assert details["source_to_target_index"] == [
        math_fixture.target.joint_names.index(name)
        for name in math_fixture.contract.robot.target_joint_names
    ]
    target_to_source = mapping.target_to_source_index()
    for source, target in enumerate(mapping.source_to_target_index):
        assert target_to_source[target] == source

    # Identity mapping is accepted when it is correct.
    identity = JointMapping.from_contract(
        stable_fixture.contract.robot, stable_fixture.target
    )
    assert identity.source_to_target_index == tuple(range(23))
    assert identity.validate()["is_bijective"] is True

    # Distinct per-joint values reach the intended physical joint.
    values = np.arange(23, dtype=np.float64) + 1.0
    target_values = mapping.source_order_vector_to_target(values)
    for source, target in enumerate(mapping.source_to_target_index):
        assert target_values[target] == values[source]
    np.testing.assert_array_equal(
        mapping.target_order_vector_to_source(target_values), values
    )

    # Ambiguous aliases are rejected.
    robot_payload = math_fixture.contract.robot.model_dump(mode="json")
    robot_payload["joint_aliases"] = {
        robot_payload["source_joint_names"][0]: robot_payload[
            "target_joint_names"
        ][1]
    }
    with pytest.raises(ValidationError):
        JointContractSpec.model_validate(robot_payload)

    # Explicit controlled subset: legs only, remaining target joints defined as
    # held at the target default.
    subset_payload = math_fixture.contract.robot.model_dump(mode="json")
    leg_names = list(math_fixture.target.joint_names[:12])
    subset_payload["source_joint_names"] = leg_names
    subset_payload["target_joint_names"] = leg_names
    subset_payload["action_joint_names"] = leg_names
    subset_payload["observation_joint_names"] = leg_names
    subset_payload["source_q_default"] = [0.0] * 12
    subset_payload["source_kp"] = [100.0] * 12
    subset_payload["source_kd"] = [2.0] * 12
    subset_payload["source_tau_limit"] = [88.0] * 12
    subset_payload["source_action_scale"] = [0.25] * 12
    subset = JointMapping.from_contract(
        JointContractSpec.model_validate(subset_payload), math_fixture.target
    )
    assert subset.is_full is False
    assert int(np.count_nonzero(subset.controlled_target_mask)) == 12
    assert subset.target_only_joint_names == tuple(
        math_fixture.target.joint_names[12:]
    )


# ---------------------------------------------------------------------------
# Test 3: quaternion and frame conversion
# ---------------------------------------------------------------------------
def test_quaternion_and_frame_conversion() -> None:
    quaternions = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.7071067811865476, 0.0, 0.0, 0.7071067811865476],
            [0.5, 0.5, 0.5, 0.5],
            [0.6532814824381883, -0.2705980500730985, 0.2705980500730985, 0.6532814824381883],
        ]
    )
    np.testing.assert_array_equal(
        quat_xyzw_to_wxyz(quat_wxyz_to_xyzw(quaternions)), quaternions
    )
    single = quaternions[1]
    np.testing.assert_array_equal(
        quat_xyzw_to_wxyz(quat_wxyz_to_xyzw(single)), single
    )

    # Known nontrivial projected gravity: +90 deg nose-up pitch is a rotation
    # about -Y and yields [-1, 0, 0].
    nose_up = np.array([math.cos(math.pi / 4), 0.0, -math.sin(math.pi / 4), 0.0])
    np.testing.assert_allclose(
        compute_projected_gravity(nose_up), [-1.0, 0.0, 0.0], atol=1e-12
    )
    np.testing.assert_allclose(
        projected_gravity_for_source(nose_up, FrameTransformSpec()),
        [-1.0, 0.0, 0.0],
        atol=1e-12,
    )

    # q and -q represent the same rotation.
    np.testing.assert_allclose(
        compute_projected_gravity(nose_up),
        compute_projected_gravity(-nose_up),
        atol=1e-12,
    )

    # Fixed 180 deg yaw target-body -> source-body frame transform.
    transform = FrameTransformSpec(
        target_to_source_rotation=(
            (-1.0, 0.0, 0.0),
            (0.0, -1.0, 0.0),
            (0.0, 0.0, 1.0),
        ),
        target_to_source_quaternion_wxyz=(0.0, 0.0, 0.0, 1.0),
    )
    vector = np.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(
        rotation_vector_to_source(vector, transform), [-1.0, -2.0, 3.0]
    )
    yaw_plus_90 = np.array(
        [math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4)]
    )
    transformed = quaternion_to_source_frame(yaw_plus_90, transform)
    np.testing.assert_allclose(
        quat_wxyz_to_matrix(transformed),
        quat_wxyz_to_matrix(
            np.array([math.cos(math.pi / 4), 0.0, 0.0, -math.sin(math.pi / 4)])
        ),
        atol=1e-12,
    )

    with pytest.raises(ValueError):
        quat_xyzw_to_wxyz(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        quat_wxyz_to_xyzw([np.nan, 0.0, 0.0, 1.0])
    with pytest.raises(ValidationError):
        FrameTransformSpec(
            target_to_source_rotation=(
                (1.0, 0.0, 0.0),
                (0.0, -1.0, 0.0),
                (0.0, 0.0, 1.0),
            )
        )


# ---------------------------------------------------------------------------
# Test 4: independent observation reconstruction parity
# ---------------------------------------------------------------------------
def test_independent_observation_reconstruction_parity(
    math_fixture: FixtureBundle, history_fixture: FixtureBundle
) -> None:
    context = _context(math_fixture, seed=21)
    expected = _independent_source_observation(
        math_fixture,
        context,
        source_prev_action=context.source_prev_action,
    )
    actual = math_fixture.adapter.source_observation_from_context(context)
    assert actual.shape == (math_fixture.input_dim,)
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0.0)

    # Explicit sign/offset conventions are applied consistently to observation
    # reconstruction as well as action conversion.
    signed_payload = math_fixture.contract.robot.model_dump(mode="json")
    first = signed_payload["source_joint_names"][0]
    signed_payload["joint_signs"] = {first: -1.0}
    signed_payload["joint_position_offsets"] = {first: 0.1}
    signed_contract = _contract_with(math_fixture, robot=signed_payload)
    signed_path = _write_contract(
        math_fixture.contract_path.parent / "signed_observation.yaml",
        signed_contract,
    )
    signed_adapter = IsaacLabPolicyAdapter(math_fixture.onnx_path, signed_path)
    signed_expected = _independent_source_observation(
        FixtureBundle(
            name=math_fixture.name,
            target=math_fixture.target,
            contract=signed_contract,
            contract_path=signed_path,
            onnx_path=math_fixture.onnx_path,
            adapter=signed_adapter,
            weights=math_fixture.weights,
            bias=math_fixture.bias,
            input_dim=math_fixture.input_dim,
            output_dim=math_fixture.output_dim,
        ),
        context,
        source_prev_action=context.source_prev_action,
    )
    signed_actual = signed_adapter.source_observation_from_context(context)
    np.testing.assert_allclose(
        signed_actual, signed_expected, atol=1e-6, rtol=0.0
    )

    # Missing raw physical state fails explicitly; it is never replaced by zeros.
    canonical_only = PolicyStepContext.from_canonical_observation(
        context.canonical_observation, cmd_vel=context.cmd_vel
    )
    with pytest.raises(ValueError, match="base_lin_vel"):
        math_fixture.adapter.predict(canonical_only.canonical_observation)

    # History ordering is term-major, oldest -> newest, repeat-first.
    history_adapter = history_fixture.adapter
    history_adapter.reset_episode()
    independent_history = _IndependentHistory()
    for step in range(3):
        step_context = _context(history_fixture, seed=30 + step)
        expected_hist = _independent_source_observation(
            history_fixture,
            step_context,
            source_prev_action=step_context.source_prev_action,
            history=independent_history,
        )
        history_adapter.predict_from_context(step_context)
        assert history_adapter.last_source_observation is not None
        np.testing.assert_allclose(
            history_adapter.last_source_observation.vector,
            expected_hist,
            atol=1e-6,
            rtol=0.0,
        )


# ---------------------------------------------------------------------------
# Test 5: action target preservation
# ---------------------------------------------------------------------------
def test_action_target_preservation(
    math_fixture: FixtureBundle, stable_fixture: FixtureBundle, tmp_path: Path
) -> None:
    source_action = np.linspace(-0.15, 0.15, 23)
    conversion = math_fixture.adapter.action_converter.convert(source_action)
    expected_target = _independent_target_action(math_fixture, source_action)
    np.testing.assert_allclose(
        conversion.target_action, expected_target, atol=1e-6, rtol=0.0
    )
    np.testing.assert_allclose(
        conversion.target_action_positions,
        conversion.target_desired_positions,
        atol=1e-6,
        rtol=0.0,
    )

    # Per-joint source scales and default offsets are applied in source order.
    contract = math_fixture.contract
    action_names = contract.robot.action_joint_names
    for index, name in enumerate(action_names):
        source_index = contract.robot.source_joint_names.index(name)
        expected_q = (
            contract.robot.source_q_default[source_index]
            + contract.robot.source_action_scale[source_index] * source_action[index]
        )
        assert conversion.source_desired_positions[index] == pytest.approx(
            expected_q, abs=1e-12
        )

    # Sign and offset conventions are explicit and invertible.
    robot_payload = math_fixture.contract.robot.model_dump(mode="json")
    first = robot_payload["source_joint_names"][0]
    robot_payload["joint_signs"] = {first: -1.0}
    robot_payload["joint_position_offsets"] = {first: 0.1}
    signed_contract = _contract_with(
        math_fixture,
        robot=robot_payload,
    )
    signed_path = _write_contract(tmp_path / "signed.yaml", signed_contract)
    signed_adapter = IsaacLabPolicyAdapter(math_fixture.onnx_path, signed_path)
    signed_conversion = signed_adapter.action_converter.convert(source_action)
    target_name = signed_contract.robot.resolved_target_name(first)
    target_index = math_fixture.target.joint_names.index(target_name)
    expected_signed = (
        -1.0 * conversion.source_desired_positions[0] + 0.1
    )
    assert signed_conversion.target_desired_positions[target_index] == pytest.approx(
        expected_signed, abs=1e-9
    )

    # Subset policy: uncontrolled target joints are explicitly held at default.
    from types import SimpleNamespace

    from g1_sim2sim.adapters import SourceActionConverter

    leg_names = list(stable_fixture.target.joint_names[:12])
    subset_robot = JointContractSpec.model_validate(
        {
            **stable_fixture.contract.robot.model_dump(mode="json"),
            "source_joint_names": leg_names,
            "target_joint_names": leg_names,
            "action_joint_names": leg_names,
            "observation_joint_names": leg_names,
            "source_q_default": [0.0] * 12,
            "source_kp": [100.0] * 12,
            "source_kd": [2.0] * 12,
            "source_tau_limit": [88.0] * 12,
            "source_action_scale": [0.25] * 12,
        }
    )
    subset = SimpleNamespace(
        robot=subset_robot,
        action=ActionContractSpec(
            semantics="position_target", action_dim=12
        ),
        action_dim=12,
    )
    subset_mapping = JointMapping.from_contract(subset_robot, stable_fixture.target)
    converter = SourceActionConverter(subset, stable_fixture.target, subset_mapping)
    subset_conversion = converter.convert(np.zeros(12))
    target_only = [
        index
        for index, name in enumerate(stable_fixture.target.joint_names)
        if name not in leg_names
    ]
    np.testing.assert_allclose(
        subset_conversion.target_desired_positions[target_only],
        stable_fixture.target.q_default[target_only],
        atol=1e-12,
    )

    # Direct torque/velocity semantics are rejected, not translated.
    torque_payload = math_fixture.contract.model_dump(mode="json")
    torque_payload["action"]["semantics"] = "torque"
    torque = ExternalPolicyContract.model_validate(torque_payload)
    from g1_sim2sim.adapters import SourceActionConverter

    with pytest.raises(ValueError, match="semantics"):
        SourceActionConverter(torque, math_fixture.target, math_fixture.adapter.mapping)

    # Source-native previous action is tracked separately from the converted
    # canonical action.
    context = _context(math_fixture, seed=44)
    math_fixture.adapter.reset_episode()
    target_action = math_fixture.adapter.predict_from_context(context)
    source_prev = math_fixture.adapter.source_prev_action
    assert source_prev.shape == (23,)
    assert math_fixture.adapter.target_prev_action.shape == (23,)
    assert not np.allclose(source_prev, target_action)
    assert not np.allclose(source_prev, context.source_prev_action)


# ---------------------------------------------------------------------------
# Test 6: inference parity and fault detection
# ---------------------------------------------------------------------------
def test_inference_parity_and_fault_detection(
    math_fixture: FixtureBundle, history_fixture: FixtureBundle
) -> None:
    context = _context(math_fixture, seed=55)
    expected_obs = _independent_source_observation(
        math_fixture, context, source_prev_action=context.source_prev_action
    )
    expected_source_action = (
        expected_obs.astype(np.float64) @ math_fixture.weights.astype(np.float64)
        + math_fixture.bias
    ).astype(np.float32)
    expected_target_action = _independent_target_action(
        math_fixture, expected_source_action
    )

    math_fixture.adapter.reset_episode()
    actual_source_action = math_fixture.adapter._run_source_inference(expected_obs)
    np.testing.assert_allclose(
        actual_source_action, expected_source_action, atol=1e-6, rtol=0.0
    )
    actual_target_action = math_fixture.adapter.predict_from_context(context)
    np.testing.assert_allclose(
        actual_target_action, expected_target_action, atol=1e-6, rtol=0.0
    )

    actual_obs = math_fixture.adapter.last_source_observation.vector
    np.testing.assert_allclose(actual_obs, expected_obs, atol=1e-6, rtol=0.0)

    # Deliberate faults produce measurable discrepancies.
    wrong_order = expected_obs.copy()
    wrong_order[9:32] = np.roll(expected_obs[9:32], 1)
    wrong_order[32:55] = np.roll(expected_obs[32:55], 1)
    assert np.max(np.abs(wrong_order - actual_obs)) > 1e-3

    wrong_scale = _independent_source_observation(
        math_fixture,
        context,
        source_prev_action=context.source_prev_action,
        wrong_ang_vel_scale=0.20,
    )
    assert np.max(np.abs(wrong_scale - actual_obs)) > 1e-4

    wrong_default = _independent_source_observation(
        math_fixture,
        context,
        source_prev_action=context.source_prev_action,
        omit_default_offset=True,
    )
    assert np.max(np.abs(wrong_default - actual_obs)) > 1e-3

    wrong_action = _independent_target_action(
        math_fixture, expected_source_action, action_scale_override=0.30
    )
    assert np.max(np.abs(wrong_action - actual_target_action)) > 1e-3

    wrong_quaternion = _independent_source_observation(
        math_fixture,
        context,
        source_prev_action=context.source_prev_action,
        wrong_quaternion_order=True,
    )
    assert np.max(np.abs(wrong_quaternion - actual_obs)) > 1e-3

    # History-order fault: term-major vs frame-major is measurably different.
    hist_adapter = history_fixture.adapter
    hist_adapter.reset_episode()
    hist_history = _IndependentHistory()
    frame_history = _IndependentHistory()
    context_a = _context(history_fixture, seed=61)
    hist_adapter.predict_from_context(context_a)
    expected_term_major = _independent_source_observation(
        history_fixture,
        context_a,
        source_prev_action=context_a.source_prev_action,
        history=hist_history,
    )
    expected_frame_major = _independent_source_observation(
        history_fixture,
        context_a,
        source_prev_action=context_a.source_prev_action,
        history=frame_history,
        frame_major=True,
    )
    assert np.max(np.abs(expected_term_major - expected_frame_major)) > 1e-3

    # Level A parity suite passes for the fixture.
    report = run_parity_suite(
        math_fixture.adapter,
        context,
        expected_source_observation=expected_obs,
        expected_source_action=expected_source_action,
        source_action=np.zeros(23),
        expected_target_action=_independent_target_action(math_fixture, np.zeros(23)),
    )
    assert report.passed, report.to_dict()
    assert report.level_d_available is False


# ---------------------------------------------------------------------------
# Test 7: stateful reset and deterministic replay
# ---------------------------------------------------------------------------
def test_stateful_adapter_reset_and_deterministic_replay(
    math_fixture: FixtureBundle,
    stable_fixture: FixtureBundle,
) -> None:
    first = IsaacLabPolicyAdapter(
        math_fixture.onnx_path, math_fixture.contract_path
    )
    second = IsaacLabPolicyAdapter(
        math_fixture.onnx_path, math_fixture.contract_path
    )
    contexts = [_context(math_fixture, seed=70 + index) for index in range(3)]
    first_outputs = [first.predict_from_context(ctx).copy() for ctx in contexts]
    second_outputs = [
        second.predict_from_context(ctx).copy() for ctx in contexts
    ]
    for left, right in zip(first_outputs, second_outputs):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(
        first.source_prev_action, second.source_prev_action
    )

    first.reset_episode()
    assert first.step_count == 0
    np.testing.assert_array_equal(first.source_prev_action, 0.0)
    assert first.observation_builder.update_count == 0
    fresh = IsaacLabPolicyAdapter(
        math_fixture.onnx_path, math_fixture.contract_path
    )
    np.testing.assert_array_equal(
        first.predict_from_context(contexts[0]),
        fresh.predict_from_context(contexts[0]),
    )

    # Independent runners are isolated.
    assert second.step_count == 3
    assert not np.array_equal(second.source_prev_action, first.source_prev_action)

    # Real episode replay resets the adapter before each episode.
    sim = G1MujocoSim()
    injector = DisturbanceInjector(sim, load_disturbance_config())
    try:
        hashes = []
        for _ in range(2):
            result = run_disturbed_episode(
                sim,
                stable_fixture.adapter,
                "push_impulse_mps",
                0.0,
                [0.2, 0.0, 0.1],
                duration_sec=0.3,
                seed=75,
                config=injector.config,
            )
            hashes.append(result.trajectory_sha256)
        assert hashes[0] == hashes[1]
        assert stable_fixture.adapter.step_count > 0
    finally:
        injector.clear_disturbances()
        sim.detach_disturbance(injector)


# ---------------------------------------------------------------------------
# Test 8: real MuJoCo episode integration
# ---------------------------------------------------------------------------
def test_real_mujoco_episode_integration(
    stable_fixture: FixtureBundle,
) -> None:
    sim = G1MujocoSim()
    config = load_disturbance_config()
    injector = DisturbanceInjector(sim, config)
    nominal_friction = injector.nominal_geom_friction
    nominal_mass = injector.nominal_body_mass
    try:
        cases = {
            "friction_scale": 0.3,
            "payload_mass_kg": 3.0,
            "push_impulse_mps": 0.5,
            "actuator_delay_ms": 20.0,
            "obs_noise_scale": 1.0,
            "pd_kp_kd_drop": 0.3,
            "solver_dt_scale": 1.0,
        }
        for axis, severity in cases.items():
            result = run_disturbed_episode(
                sim,
                stable_fixture.adapter,
                axis,
                severity,
                [0.2, 0.0, 0.1],
                duration_sec=0.4,
                seed=80,
                config=config,
                capture_trace=True,
            )
            assert result.axis_name == axis
            assert result.adapter_metadata is not None
            assert axis in result.adapter_metadata["disturbance_compatibility"]
            assert result.termination_reason in (
                "completed",
                "fall",
                "numerical_failure",
                "inference_error",
                "simulation_error",
            )
            assert result.trace is not None
            assert result.trace["action"].shape[1] == 23
            assert np.all(np.isfinite(result.trace["action"]))
            if result.termination_reason == "completed":
                assert result.survived is True
                assert result.vx_rmse is not None
                assert result.mean_torque_norm is not None
            else:
                assert result.error_message or result.is_fallen
        np.testing.assert_array_equal(
            sim.model.geom_friction, nominal_friction
        )
        np.testing.assert_array_equal(sim.model.body_mass, nominal_mass)
        assert injector.active_axis is None
    finally:
        injector.clear_disturbances()
        sim.detach_disturbance(injector)


# ---------------------------------------------------------------------------
# Test 9: statistical evaluation, search, and cache integration
# ---------------------------------------------------------------------------
def _protocol(
    cache_dir: Path,
    *,
    n_trials: int,
    duration: float,
    axis: str,
    severity: float,
) -> EvaluationProtocol:
    base = load_benchmark_config("smoke")
    return base.protocol.with_overrides(
        n_trials=n_trials,
        duration_sec=duration,
        master_seed=2026,
        axis_name=axis,
        severity=severity,
        cache_dir=str(cache_dir),
        scenario_profile=base.protocol.scenario_profile.model_copy(
            update={
                "name": "fixed_forward",
                "fixed_command": (0.2, 0.0, 0.1),
                "command_bounds": None,
            }
        ),
    )


def test_statistical_evaluation_search_and_cache_integration(
    stable_fixture: FixtureBundle, tmp_path: Path
) -> None:
    disturbance_config = load_disturbance_config()
    axis_spec = disturbance_config.axis("push_impulse_mps")
    cache_dir = tmp_path / "cache"
    cache = ResultCache(cache_dir)
    sim = G1MujocoSim()
    injector = DisturbanceInjector(sim, disturbance_config)
    protocol = _protocol(
        cache_dir, n_trials=2, duration=0.3, axis="push_impulse_mps", severity=0.0
    )
    ledger = SeedLedger.from_protocol(protocol, axis_spec, severity=0.0)
    try:
        cold = evaluate_policy_batch(
            sim,
            stable_fixture.adapter,
            axis_spec,
            0.0,
            protocol,
            seed_ledger=ledger,
            cache=cache,
            disturbance_config=disturbance_config,
        )
        assert cold.policy_provenance["source"] == "external_reference"
        assert cold.simulator_episodes_executed == 2
        assert cold.cache_hits == 0
        assert all(ep.adapter_metadata is not None for ep in cold.episodes)
        cold_hashes = [ep.trajectory_sha256 for ep in cold.episodes]
        cold_rmse = cold.batch_metrics.valid_vx_rmse_mean

        warm = evaluate_policy_batch(
            sim,
            stable_fixture.adapter,
            axis_spec,
            0.0,
            protocol,
            seed_ledger=ledger,
            cache=cache,
            disturbance_config=disturbance_config,
        )
        assert warm.cache_hits == 2
        assert warm.simulator_episodes_executed == 0
        assert [ep.trajectory_sha256 for ep in warm.episodes] == cold_hashes
        assert warm.batch_metrics.valid_vx_rmse_mean == pytest.approx(cold_rmse)

        # Changing only confidence reuses episode results while changing the
        # batch summary identity.
        confidence_protocol = protocol.with_overrides(confidence=0.99)
        confidence_result = evaluate_policy_batch(
            sim,
            stable_fixture.adapter,
            axis_spec,
            0.0,
            confidence_protocol,
            seed_ledger=ledger,
            cache=cache,
            disturbance_config=disturbance_config,
        )
        assert confidence_result.cache_hits == 2
        assert confidence_result.simulator_episodes_executed == 0
        assert [ep.trajectory_sha256 for ep in confidence_result.episodes] == cold_hashes
        assert confidence_result.batch_result_key != warm.batch_result_key

        # Changing mapping semantics invalidates episode keys.
        changed_payload = stable_fixture.contract.model_dump(mode="json")
        changed_payload["robot"]["target_joint_names"] = list(
            reversed(changed_payload["robot"]["target_joint_names"])
        )
        changed_payload["robot"]["source_joint_names"] = list(
            reversed(changed_payload["robot"]["source_joint_names"])
        )
        changed_payload["robot"]["observation_joint_names"] = list(
            reversed(changed_payload["robot"]["observation_joint_names"])
        )
        changed_payload["robot"]["action_joint_names"] = list(
            reversed(changed_payload["robot"]["action_joint_names"])
        )
        changed_payload["robot"]["source_q_default"] = list(
            reversed(changed_payload["robot"]["source_q_default"])
        )
        changed_payload["robot"]["source_kp"] = list(
            reversed(changed_payload["robot"]["source_kp"])
        )
        changed_payload["robot"]["source_kd"] = list(
            reversed(changed_payload["robot"]["source_kd"])
        )
        changed_payload["robot"]["source_tau_limit"] = list(
            reversed(changed_payload["robot"]["source_tau_limit"])
        )
        changed_payload["robot"]["source_action_scale"] = list(
            reversed(changed_payload["robot"]["source_action_scale"])
        )
        changed = ExternalPolicyContract.model_validate(changed_payload)
        changed_path = _write_contract(tmp_path / "changed.yaml", changed)
        changed_adapter = IsaacLabPolicyAdapter(
            stable_fixture.onnx_path, changed_path
        )
        changed_result = evaluate_policy_batch(
            sim,
            changed_adapter,
            axis_spec,
            0.0,
            protocol,
            seed_ledger=ledger,
            cache=cache,
            disturbance_config=disturbance_config,
        )
        assert changed_result.policy_id == stable_fixture.contract.identity.policy_id
        assert changed_result.cache_hits == 0
        assert changed_result.simulator_episodes_executed == 2
        assert changed_result.episode_cache_keys != cold.episode_cache_keys

        # A physical fall is a valid cached outcome.
        fall_protocol = _protocol(
            cache_dir,
            n_trials=1,
            duration=1.5,
            axis="push_impulse_mps",
            severity=2.5,
        )
        fall_ledger = SeedLedger.from_protocol(fall_protocol, axis_spec, severity=2.5)
        fall_cold = evaluate_policy_batch(
            sim,
            stable_fixture.adapter,
            axis_spec,
            2.5,
            fall_protocol,
            seed_ledger=fall_ledger,
            cache=cache,
            disturbance_config=disturbance_config,
        )
        assert fall_cold.episodes[0].termination_reason == "fall"
        fall_hash = fall_cold.episodes[0].trajectory_sha256
        fall_warm = evaluate_policy_batch(
            sim,
            stable_fixture.adapter,
            axis_spec,
            2.5,
            fall_protocol,
            seed_ledger=fall_ledger,
            cache=cache,
            disturbance_config=disturbance_config,
        )
        assert fall_warm.cache_hits == 1
        assert fall_warm.simulator_episodes_executed == 0
        assert fall_warm.episodes[0].trajectory_sha256 == fall_hash
        assert fall_warm.episodes[0].termination_reason == "fall"

        # Radius search over a real physics adapter. The status may be censored,
        # nominal-failed, or monotonic; the test asserts honest reporting rather
        # than a particular physical radius.
        search_protocol = _protocol(
            cache_dir,
            n_trials=2,
            duration=0.4,
            axis="push_impulse_mps",
            severity=0.0,
        )
        search_ledger = SeedLedger.from_protocol(
            search_protocol, axis_spec, severity=0.0
        )
        search = SearchConfig(
            screening_points=2,
            tol=0.5,
            max_iterations=1,
            max_evaluations=3,
        )
        radius = find_robustness_radius(
            sim,
            stable_fixture.adapter,
            axis_spec,
            search_protocol,
            seed_ledger=search_ledger,
            cache=cache,
            search=search,
            disturbance_config=disturbance_config,
        )
        assert radius.axis_name == "push_impulse_mps"
        assert radius.policy_provenance["source"] == "external_reference"
        assert radius.status in (
            "monotonic_converged",
            "non_monotonic",
            "upper_bound_censored",
            "quantized",
            "budget_exhausted",
            "nominal_failed",
            "nominal_tracking_failed",
            "indeterminate",
        )
        assert radius.n_trials == 2
    finally:
        injector.clear_disturbances()
        sim.detach_disturbance(injector)


# ---------------------------------------------------------------------------
# Task 8 reproducibility audit regression (zero-severity axis invariance)
# ---------------------------------------------------------------------------
def test_zero_severity_axes_share_nominal_scenarios() -> None:
    from g1_sim2sim.benchmark import CommandBounds, ScenarioProfile
    from g1_sim2sim.inference import OnnxPolicyRunner

    config = load_disturbance_config()
    base = load_benchmark_config("smoke")
    profile = ScenarioProfile(
        name="sampled_forward",
        command_bounds=CommandBounds(
            vx=(0.15, 0.45), vy=(0.0, 0.0), wz=(0.0, 0.0)
        ),
    )
    axes = ("push_impulse_mps", "obs_noise_scale", "friction_scale")
    ledgers = {}
    for axis in axes:
        protocol = base.protocol.with_overrides(
            n_trials=3,
            duration_sec=0.3,
            master_seed=2026,
            axis_name=axis,
            severity=0.0,
            scenario_profile=profile,
        )
        ledgers[axis] = SeedLedger.from_protocol(
            protocol, config.axis(axis), severity=0.0
        )
    reference = ledgers[axes[0]]
    for axis in axes[1:]:
        other = ledgers[axis]
        assert [t.cmd_vel for t in other.trials] == [
            t.cmd_vel for t in reference.trials
        ]
        assert [t.command_seed for t in other.trials] == [
            t.command_seed for t in reference.trials
        ]
        assert [t.initial_state_seed for t in other.trials] == [
            t.initial_state_seed for t in reference.trials
        ]
        assert [t.episode_seed for t in other.trials] == [
            t.episode_seed for t in reference.trials
        ]
        assert [t.disturbance_seed for t in other.trials] != [
            t.disturbance_seed for t in reference.trials
        ]

    sim = G1MujocoSim()
    runner = OnnxPolicyRunner(REPO_ROOT / "artifacts" / "policies" / "full_dr_seed101.onnx")
    injector = DisturbanceInjector(sim, config)
    try:
        trajectory_hashes = {}
        for axis in axes:
            protocol = base.protocol.with_overrides(
                n_trials=3,
                duration_sec=0.3,
                master_seed=2026,
                axis_name=axis,
                severity=0.0,
                scenario_profile=profile,
            )
            batch = evaluate_policy_batch(
                sim,
                runner,
                config.axis(axis),
                0.0,
                protocol,
                seed_ledger=ledgers[axis],
                disturbance_config=config,
            )
            trajectory_hashes[axis] = [
                episode.trajectory_sha256 for episode in batch.episodes
            ]
        assert trajectory_hashes[axes[0]] == trajectory_hashes[axes[1]]
        assert trajectory_hashes[axes[0]] == trajectory_hashes[axes[2]]
    finally:
        injector.clear_disturbances()
        sim.detach_disturbance(injector)


# ---------------------------------------------------------------------------
# Test 10: ROS 2 and CLI integration
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module", autouse=True)
def _ros_context():
    import rclpy

    if not rclpy.ok():
        rclpy.init()
    yield
    if rclpy.ok():
        rclpy.shutdown()


class _ExternalRosHarness:
    def __init__(self, onnx_path: Path, contract_path: Path, *, enable_disturbances: bool = False) -> None:
        import rclpy
        from geometry_msgs.msg import TwistStamped
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from sensor_msgs.msg import Imu, JointState
        from std_msgs.msg import Float64MultiArray

        assert rclpy.ok()
        from g1_sim2sim.ros_nodes.onnx_policy_node import OnnxPolicyNode

        self.received: dict[str, Any] = {}
        self.executor = SingleThreadedExecutor()
        self.probe = Node(f"g1_external_probe_{uuid.uuid4().hex[:8]}")
        self.policy = OnnxPolicyNode(
            policy_kind="external",
            onnx_path=onnx_path,
            external_policy_contract=contract_path,
            enable_timer=False,
            enable_disturbances=enable_disturbances,
        )
        self.executor.add_node(self.probe)
        self.executor.add_node(self.policy)
        for topic, key in (
            ("/g1/joint_cmd", "joint_cmd"),
            ("/g1/policy_obs", "policy_obs"),
            ("/g1/source_policy_obs", "source_policy_obs"),
        ):
            self.probe.create_subscription(
                Float64MultiArray,
                topic,
                lambda msg, key=key: self.received.__setitem__(key, msg),
                10,
            )
        self.cmd_pub = self.probe.create_publisher(
            __import__("geometry_msgs.msg", fromlist=["Twist"]).Twist,
            "/cmd_vel",
            10,
        )
        self.joint_pub = self.probe.create_publisher(
            JointState, "/g1/joint_states", 10
        )
        self.imu_pub = self.probe.create_publisher(Imu, "/g1/imu", 10)
        self.twist_pub = self.probe.create_publisher(
            TwistStamped, "/g1/pelvis_twist", 10
        )
        self.spin_for(0.2)

    def spin_for(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.executor.spin_once(timeout_sec=0.01)

    def publish_state(self, stamp_ns: int, *, q: np.ndarray | None = None) -> None:
        from geometry_msgs.msg import Twist, TwistStamped
        from sensor_msgs.msg import Imu, JointState

        stamp = type(self.policy.get_clock().now().to_msg())()
        stamp.sec = int(stamp_ns // 1_000_000_000)
        stamp.nanosec = int(stamp_ns % 1_000_000_000)
        positions = np.zeros(23) if q is None else np.asarray(q, dtype=np.float64)
        joint_state = JointState()
        joint_state.header.stamp = stamp
        joint_state.name = list(self.policy.contract.joint_names)
        joint_state.position = [float(value) for value in positions]
        joint_state.velocity = [0.0] * 23
        self.joint_pub.publish(joint_state)
        imu = Imu()
        imu.header.stamp = stamp
        imu.orientation.w = 1.0
        self.imu_pub.publish(imu)
        twist = TwistStamped()
        twist.header.stamp = stamp
        self.twist_pub.publish(twist)
        command = Twist()
        command.linear.x = 0.2
        command.angular.z = 0.1
        self.cmd_pub.publish(command)
        self.spin_for(0.15)

    def close(self) -> None:
        self.executor.remove_node(self.policy)
        self.executor.remove_node(self.probe)
        self.executor.shutdown()
        self.policy.destroy_node()
        self.probe.destroy_node()


def test_ros2_and_cli_integration(
    math_fixture: FixtureBundle, stable_fixture: FixtureBundle, tmp_path: Path, capsys
) -> None:
    harness = _ExternalRosHarness(
        math_fixture.onnx_path, math_fixture.contract_path
    )
    try:
        harness.publish_state(1_000_000_000)
        action = harness.policy.step_once()
        assert action is not None
        harness.spin_for(0.1)
        assert len(harness.received["joint_cmd"].data) == 23
        assert len(harness.received["policy_obs"].data) == 78
        assert len(harness.received["source_policy_obs"].data) == math_fixture.input_dim
        adapter = harness.policy.external_adapter
        assert adapter is not None
        step_count = adapter.step_count
        # Duplicate timestamp does not update history or inference count.
        harness.policy._on_timer()
        assert adapter.step_count == step_count
        # A new matched timestamp advances exactly once.
        harness.publish_state(1_020_000_000)
        harness.policy._on_timer()
        assert adapter.step_count == step_count + 1

        # Reset clears source previous action and observation history.
        harness.policy.reset_episode_state()
        assert adapter.step_count == 0
        np.testing.assert_array_equal(adapter.source_prev_action, 0.0)
        assert adapter.observation_builder.update_count == 0
        harness.publish_state(1_040_000_000)
        assert harness.policy.step_once() is not None
    finally:
        harness.close()

    # Observation-noise integration through the existing policy-side command.
    noisy_harness = _ExternalRosHarness(
        math_fixture.onnx_path,
        math_fixture.contract_path,
        enable_disturbances=True,
    )
    try:
        from std_msgs.msg import String

        noisy_harness.publish_state(2_000_000_000)
        noisy_harness.policy._on_obs_noise_cmd(
            String(data='{"axis":"obs_noise_scale","severity":2.0,"seed":123}')
        )
        assert noisy_harness.policy.noise_active is True
        assert noisy_harness.policy.step_once() is not None
        noisy_harness.spin_for(0.1)
        assert len(noisy_harness.received["source_policy_obs"].data) == math_fixture.input_dim
    finally:
        noisy_harness.close()

    # CLI inspection, validation, parity, nominal fixture smoke, and registry list.
    from g1_sim2sim.adapters.cli import main as reference_main

    assert (
        reference_main(
            [
                "inspect",
                "--onnx-path",
                str(math_fixture.onnx_path),
                "--mapping",
                str(math_fixture.contract_path),
                "--json",
            ]
        )
        == 0
    )
    inspect_payload = json.loads(capsys.readouterr().out)
    assert inspect_payload["compatibility_status"] == COMPATIBLE_WITH_EXPLICIT_ADAPTER
    assert inspect_payload["source_observation_dim"] == math_fixture.input_dim

    assert (
        reference_main(
            [
                "validate",
                "--onnx-path",
                str(math_fixture.onnx_path),
                "--mapping",
                str(math_fixture.contract_path),
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert (
        reference_main(
            [
                "parity",
                "--onnx-path",
                str(math_fixture.onnx_path),
                "--mapping",
                str(math_fixture.contract_path),
            ]
        )
        == 0
    )
    capsys.readouterr()

    output = tmp_path / "nominal.json"
    assert (
        reference_main(
            [
                "nominal",
                "--onnx-path",
                str(stable_fixture.onnx_path),
                "--mapping",
                str(stable_fixture.contract_path),
                "--allow-synthetic",
                "--n-trials",
                "1",
                "--duration",
                "0.2",
                "--scenario-profile",
                "fixed_forward",
                "--vx",
                "0.0",
                "--vy",
                "0.0",
                "--wz",
                "0.0",
                "--no-cache",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["evidence_level"] == "synthetic_fixture_smoke"
    assert payload["adapter_metadata"]["identity"]["policy_provenance"] == (
        "synthetic_adapter_fixture"
    )
    capsys.readouterr()

    assert reference_main(["list", "--json"]) == 0
    registry = json.loads(capsys.readouterr().out)
    assert len(registry["calibrated_family"]) == 21
    assert registry["task10_handoff"]["external_reference_is_separate_group"] is True

    # Native default launch behavior remains unchanged.
    import importlib.util

    launch_path = REPO_ROOT / "src" / "g1_sim2sim" / "launch" / "sim2sim_g1.launch.py"
    spec = importlib.util.spec_from_file_location("sim2sim_g1_launch_task9", launch_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    description = module.generate_launch_description()
    argument_names = {
        entity.name for entity in description.entities if hasattr(entity, "name")
    }
    assert "policy_kind" in argument_names
    assert "external_policy_contract" in argument_names
    assert Path(module.resolve_onnx_path("full_dr", "101")).is_file()

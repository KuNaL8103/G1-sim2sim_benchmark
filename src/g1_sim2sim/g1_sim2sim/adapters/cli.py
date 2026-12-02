"""External reference-policy inspection, validation, and evaluation CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..benchmark import (
    CacheIdentityContext,
    ResultCache,
    SeedLedger,
    TrackingThresholds,
    benchmark_preset_names,
    evaluate_acceptance,
    evaluate_policy_batch,
    load_benchmark_config,
)
from ..contract import (
    G1Contract,
    assemble_observation,
    compute_projected_gravity,
    load_contract,
)
from ..disturbances import load_disturbance_config
from .contract import (
    ARTIFACT_UNAVAILABLE,
    COMPATIBLE,
    COMPATIBLE_WITH_EXPLICIT_ADAPTER,
    INSUFFICIENT_METADATA,
    PROVENANCE_SYNTHETIC,
    ExternalPolicyContract,
    classify_compatibility,
    inspect_onnx_artifact,
    load_external_contract,
    sha256_file,
    validate_onnx_signature,
)
from .isaac_lab_adapter import IsaacLabPolicyAdapter
from .parity import run_parity_suite
from .registry import (
    load_candidate_registry,
    merged_registry,
    register_policy,
)

REFERENCE_CLI_SCHEMA_VERSION = "1.0"


def _add_contract_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--onnx-path", required=True)
    parser.add_argument("--mapping", required=True, help="external policy contract YAML")
    parser.add_argument("--target-contract", default="")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--allow-unverified-provenance", action="store_true")


def _target_contract(path: str) -> G1Contract:
    return load_contract(path or None)


def _inspection_payload(
    onnx_path: str | Path,
    mapping_path: str | Path,
    target_contract: G1Contract,
) -> tuple[dict[str, Any], ExternalPolicyContract | None]:
    onnx = Path(onnx_path).expanduser()
    mapping = Path(mapping_path).expanduser()
    payload: dict[str, Any] = {
        "schema_version": REFERENCE_CLI_SCHEMA_VERSION,
        "onnx_path": str(onnx),
        "contract_path": str(mapping),
        "compatibility_status": ARTIFACT_UNAVAILABLE,
        "executable": False,
        "reasons": [],
        "missing_evidence": [],
        "warnings": [],
    }
    if not onnx.is_file():
        payload["reasons"].append(f"ONNX artifact not found: {onnx}")
        payload["missing_evidence"].append("onnx_artifact")
        return payload, None
    payload["artifact_sha256"] = sha256_file(onnx)
    try:
        contract = load_external_contract(mapping)
    except (FileNotFoundError, ValueError) as exc:
        payload["compatibility_status"] = INSUFFICIENT_METADATA
        payload["reasons"].append(str(exc))
        payload["missing_evidence"].append("validated_external_contract")
        return payload, None

    payload.update(
        {
            "policy_id": contract.identity.policy_id,
            "policy_source": contract.identity.policy_source,
            "policy_provenance": contract.identity.policy_provenance,
            "training_framework": contract.identity.training_framework,
            "training_framework_version": (
                contract.identity.training_framework_version
            ),
            "training_backend": contract.identity.training_backend,
            "training_task": contract.identity.training_task,
            "training_seed": contract.identity.training_seed,
            "source_revision": contract.identity.source_revision,
            "license": contract.identity.license,
            "source_artifact_sha256": contract.identity.source_artifact_sha256
            or None,
            "source_robot_model": contract.robot.source_robot_model,
            "target_robot_model": contract.robot.target_robot_model,
            "controlled_joint_names": list(contract.robot.action_joint_names),
            "source_observation_dim": contract.observation_dim,
            "source_action_dim": contract.action_dim,
            "observation_terms": list(contract.observations.term_names),
            "history_required": contract.observations.history_required,
            "history_layout": contract.observations.history_layout,
            "normalization_embedded": contract.inference.normalization_embedded,
            "control_hz": float(contract.inference.control_hz),
            "source_actuator_profile": {
                "kp": list(contract.robot.source_kp),
                "kd": list(contract.robot.source_kd),
                "tau_limit": list(contract.robot.source_tau_limit),
                "action_scale": list(contract.robot.source_action_scale),
                "q_default": list(contract.robot.source_q_default),
            },
            "contract_sha256": contract.digest(),
        }
    )
    declared_sha256 = contract.identity.onnx_sha256
    if payload["artifact_sha256"] != declared_sha256:
        payload["compatibility_status"] = INSUFFICIENT_METADATA
        payload["reasons"].append(
            "artifact SHA-256 does not match the external policy contract"
        )
        payload["missing_evidence"].append("artifact_hash_match")
        return payload, contract

    try:
        signature = inspect_onnx_artifact(onnx)
        signature_notes = validate_onnx_signature(signature, contract)
        payload["onnx_signature"] = signature.to_dict()
        payload["warnings"].extend(signature_notes)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        payload["compatibility_status"] = INSUFFICIENT_METADATA
        payload["reasons"].append(f"ONNX signature validation failed: {exc}")
        payload["missing_evidence"].append("matching_onnx_signature")
        return payload, contract

    compatibility = classify_compatibility(contract, target_contract)
    payload["compatibility_status"] = compatibility.status
    payload["executable"] = compatibility.is_executable
    payload["reasons"].extend(compatibility.reasons)
    payload["warnings"].extend(compatibility.warnings)
    payload["mapping"] = {
        "mapped_source_joints": compatibility.mapped_source_joints,
        "source_only_joints": list(compatibility.source_only_joints),
        "target_only_joints": list(compatibility.target_only_joints),
        "source_to_target_index": [
            target_contract.joint_names.index(
                contract.robot.resolved_target_name(source)
            )
            if contract.robot.resolved_target_name(source)
            in target_contract.joint_names
            else -1
            for source in contract.robot.source_joint_names
        ],
    }
    payload["actuator_differences"] = {
        "kp_relative": compatibility.kp_differences,
        "kd_relative": compatibility.kd_differences,
        "tau_limit_relative": compatibility.tau_limit_differences,
    }
    if not contract.identity.training_seed and contract.identity.training_seed != 0:
        payload["missing_evidence"].append("training_seed")
    if not contract.identity.source_artifact_sha256:
        payload["missing_evidence"].append("source_artifact_sha256")
    if any(
        term.normalization == "external"
        for term in contract.observations.terms
    ):
        payload["missing_evidence"].append("external_normalization_implementation")
    if contract.identity.policy_provenance == "unverified":
        payload["missing_evidence"].append("verified_training_provenance")
    return payload, contract


def _print_payload(payload: dict[str, Any], *, json_output: bool) -> None:
    if json_output:
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
        return
    print(f"Policy: {payload.get('policy_id', 'unknown')}")
    print(
        f"Artifact: {payload.get('onnx_path')} "
        f"sha256={payload.get('artifact_sha256')}"
    )
    print(
        f"Provenance: level={payload.get('policy_provenance')} "
        f"framework={payload.get('training_framework')} "
        f"backend={payload.get('training_backend')} "
        f"task={payload.get('training_task')} "
        f"revision={payload.get('source_revision')}"
    )
    print(
        f"Robot: source={payload.get('source_robot_model')} "
        f"target={payload.get('target_robot_model')}"
    )
    signature = payload.get("onnx_signature", {})
    print(
        f"ONNX inputs: {signature.get('input_names')} "
        f"{signature.get('input_shapes')} {signature.get('input_dtypes')}"
    )
    print(
        f"ONNX outputs: {signature.get('output_names')} "
        f"{signature.get('output_shapes')} {signature.get('output_dtypes')}"
    )
    print(
        f"Source observation/action dims: "
        f"{payload.get('source_observation_dim')}/"
        f"{payload.get('source_action_dim')}; "
        f"control={payload.get('control_hz')} Hz; "
        f"history={payload.get('history_required')} "
        f"({payload.get('history_layout')})"
    )
    print(
        f"Normalization embedded: {payload.get('normalization_embedded')}; "
        f"controlled joints={payload.get('controlled_joint_names')}"
    )
    print(f"Compatibility: {payload.get('compatibility_status')}")
    for reason in payload.get("reasons", []):
        print(f"  reason: {reason}")
    for warning in payload.get("warnings", []):
        print(f"  warning: {warning}")
    if payload.get("missing_evidence"):
        print(f"Missing evidence: {payload['missing_evidence']}")


def _run_inspect(args: argparse.Namespace) -> int:
    target = _target_contract(args.target_contract)
    payload, _ = _inspection_payload(args.onnx_path, args.mapping, target)
    _print_payload(payload, json_output=args.json)
    return 0


def _run_validate(args: argparse.Namespace) -> int:
    target = _target_contract(args.target_contract)
    payload, _ = _inspection_payload(args.onnx_path, args.mapping, target)
    _print_payload(payload, json_output=args.json)
    if payload.get("compatibility_status") in (
        COMPATIBLE,
        COMPATIBLE_WITH_EXPLICIT_ADAPTER,
    ):
        if not args.json:
            print("Validation: PASS (executable with the declared adapter)")
        return 0
    if not args.json:
        print("Validation: REJECTED", file=sys.stderr)
    return 2


def _run_register(args: argparse.Namespace) -> int:
    target = _target_contract(args.target_contract)
    adapter = IsaacLabPolicyAdapter(
        args.onnx_path,
        args.mapping,
        target_contract=target,
        allow_unverified_provenance=args.allow_unverified_provenance,
    )
    metadata = adapter.get_policy_metadata()
    entry = register_policy(
        metadata,
        onnx_path=args.onnx_path,
        contract_path=args.mapping,
        registry_path=args.registry or None,
        notes=args.notes,
    )
    print(json.dumps(entry, indent=2, sort_keys=True, allow_nan=False))
    print(f"Registered {entry['policy_id']} in {args.registry or 'default registry'}")
    return 0


def _deterministic_context(
    adapter: IsaacLabPolicyAdapter,
    *,
    seed: int,
) -> Any:
    from .observations import PolicyStepContext

    target = adapter.contract
    rng = np.random.default_rng(seed)
    q = rng.uniform(-0.15, 0.15, size=target.num_joints)
    dq = rng.uniform(-0.5, 0.5, size=target.num_joints)
    axis = rng.normal(size=4)
    axis /= np.linalg.norm(axis)
    angle = 0.35
    quat = np.concatenate(
        [[np.cos(angle / 2.0)], np.sin(angle / 2.0) * axis[:3]]
    )
    cmd = np.array([0.25, -0.05, 0.15])
    obs = assemble_observation(
        np.array([0.1, -0.2, 0.3]),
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
    context.base_ang_vel_body = np.array([0.1, -0.2, 0.3])
    context.projected_gravity = compute_projected_gravity(quat)
    context.sim_time = 1.23
    context.source_prev_action = np.zeros(
        adapter.external_contract.action_dim, dtype=np.float32
    )
    return context


def _run_parity(args: argparse.Namespace) -> int:
    target = _target_contract(args.target_contract)
    adapter = IsaacLabPolicyAdapter(
        args.onnx_path,
        args.mapping,
        target_contract=target,
        allow_unverified_provenance=args.allow_unverified_provenance,
    )
    context = _deterministic_context(adapter, seed=args.seed)
    expected_observation = None
    expected_action = None
    if args.expected_observation:
        expected_observation = np.load(args.expected_observation)
    if args.expected_action:
        expected_action = np.load(args.expected_action)
    report = run_parity_suite(
        adapter,
        context,
        expected_source_observation=expected_observation,
        expected_source_action=expected_action,
        source_action=np.zeros(adapter.external_contract.action_dim),
    )
    payload = report.to_dict()
    payload["adapter_metadata"] = adapter.get_policy_metadata()
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    return 0 if report.passed else 2


def _build_protocol(args: argparse.Namespace):
    from ..benchmark import CommandBounds, EvaluationProtocol, ScenarioProfile

    base = load_benchmark_config(args.preset, args.config or None)
    axis_name = args.axis or base.protocol.axis_name
    disturbance_config = load_disturbance_config()
    axis_spec = disturbance_config.axis(axis_name)
    profile_name = args.scenario_profile or base.protocol.scenario_profile.name
    if profile_name == "fixed_forward":
        base_command = (
            base.protocol.scenario_profile.fixed_command
            if base.protocol.scenario_profile.name == "fixed_forward"
            and base.protocol.scenario_profile.fixed_command is not None
            else (0.3, 0.0, 0.0)
        )
        values = list(base_command)
        for index, value in enumerate((args.vx, args.vy, args.wz)):
            if value is not None:
                values[index] = float(value)
        profile = ScenarioProfile(
            name="fixed_forward", fixed_command=tuple(values)
        )
    elif profile_name == "sampled_forward":
        profile = ScenarioProfile(
            name="sampled_forward",
            command_bounds=CommandBounds(
                vx=(0.15, 0.45), vy=(0.0, 0.0), wz=(0.0, 0.0)
            ),
        )
    else:
        profile = ScenarioProfile(
            name="sampled_multi_axis",
            command_bounds=CommandBounds(
                vx=(-0.2, 0.4), vy=(-0.1, 0.1), wz=(-0.3, 0.3)
            ),
        )
    tracking = None
    values = (args.max_vx_rmse, args.max_vy_rmse, args.max_wz_rmse)
    if any(value is not None for value in values):
        if any(value is None for value in values):
            raise ValueError(
                "tracking qualification requires all three RMSE thresholds"
            )
        tracking = TrackingThresholds(
            max_vx_rmse=float(args.max_vx_rmse),
            max_vy_rmse=float(args.max_vy_rmse),
            max_wz_rmse=float(args.max_wz_rmse),
            description="Predeclared external-policy tracking thresholds",
        )
    protocol = base.protocol.with_overrides(
        axis_name=axis_name,
        severity=float(args.severity),
        scenario_profile=profile,
        n_trials=int(args.n_trials or base.protocol.n_trials),
        duration_sec=float(args.duration or base.protocol.duration_sec),
        master_seed=int(
            args.master_seed
            if args.master_seed is not None
            else base.protocol.master_seed
        ),
        cache_dir=str(args.cache_dir or base.protocol.cache_dir),
        tracking_thresholds=tracking,
        policy_provenance_requirement="non_calibrated_only",
    )
    return base, protocol, disturbance_config, axis_spec


def _run_nominal(args: argparse.Namespace) -> int:
    target = _target_contract(args.target_contract)
    adapter = IsaacLabPolicyAdapter(
        args.onnx_path,
        args.mapping,
        target_contract=target,
        allow_unverified_provenance=args.allow_unverified_provenance,
    )
    provenance = adapter.external_contract.identity.policy_provenance
    if provenance == PROVENANCE_SYNTHETIC and not args.allow_synthetic:
        raise ValueError(
            "refusing to present a synthetic fixture as a genuine reference "
            "evaluation; pass --allow-synthetic only for labeled fixture smoke "
            "runs"
        )
    base, protocol, disturbance_config, axis_spec = _build_protocol(args)
    if adapter.compatibility.status not in (
        COMPATIBLE,
        COMPATIBLE_WITH_EXPLICIT_ADAPTER,
    ):
        raise ValueError(
            f"adapter compatibility status {adapter.compatibility.status!r} is "
            "not executable"
        )
    ledger = SeedLedger.from_protocol(
        protocol, axis_spec, severity=protocol.severity
    )
    cache = None
    if not args.no_cache:
        cache = ResultCache(protocol.cache_dir)
    from ..disturbances import DisturbanceInjector
    from ..sim import G1MujocoSim

    sim = G1MujocoSim()
    injector = DisturbanceInjector(sim, disturbance_config)
    try:
        result = evaluate_policy_batch(
            sim,
            adapter,
            axis_spec,
            protocol.severity,
            protocol,
            seed_ledger=ledger,
            cache=cache,
            cache_context=(
                None
                if cache is None
                else CacheIdentityContext.from_sim_runner(
                    sim, adapter, disturbance_config
                )
            ),
            disturbance_config=disturbance_config,
        )
    finally:
        injector.clear_disturbances()
        sim.detach_disturbance(injector)
    decision = evaluate_acceptance(
        result.batch_metrics,
        protocol.max_fall_rate,
        protocol.acceptance_mode,
        protocol.tracking_thresholds,
    )
    evidence_level = {
        "synthetic_adapter_fixture": "synthetic_fixture_smoke",
        "externally_sourced_documented": "documented_external_policy_mujoco",
        "verified_isaac_lab_physx": "verified_physx_policy_mujoco_evaluation",
        "unverified": "unverified_external_policy_mujoco",
    }.get(provenance, "unverified_external_policy_mujoco")
    payload = {
        "schema_version": REFERENCE_CLI_SCHEMA_VERSION,
        "evidence_level": evidence_level,
        "adapter_metadata": adapter.get_policy_metadata(),
        "protocol": protocol.to_dict(),
        "batch_result": result.to_dict(),
        "acceptance": decision.to_dict(),
    }
    if args.output:
        output = Path(args.output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    metrics = result.batch_metrics
    if not metrics.batch_valid:
        return 3
    return 0


def _run_list(args: argparse.Namespace) -> int:
    payload = merged_registry(
        candidate_path=args.candidate_registry or None,
        local_path=args.registry or None,
    )
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
        return 0
    calibrated = payload["calibrated_family"]
    print(f"Calibrated family: {len(calibrated)} ONNX artifacts")
    candidates = payload["candidate_registry"].get("candidates", [])
    print(f"Reference candidates: {len(candidates)}")
    for candidate in candidates:
        print(
            f"  - {candidate.get('candidate_id')}: "
            f"{candidate.get('compatibility_status')} "
            f"({candidate.get('training_framework')}/"
            f"{candidate.get('training_backend')})"
        )
    policies = payload["local_registry"].get("policies", [])
    print(f"Registered local reference policies: {len(policies)}")
    for policy in policies:
        print(
            f"  - {policy.get('policy_id')}: "
            f"{policy.get('compatibility_status')} "
            f"{policy.get('onnx_path')}"
        )
    print("Synthetic fixtures: 1 (never genuine transfer evidence)")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Inspect, validate, register, and evaluate provenance-aware external "
            "Isaac Lab / PhysX policies."
        )
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    inspect = subparsers.add_parser("inspect", help="inspect artifact and contract")
    _add_contract_arguments(inspect)

    validate = subparsers.add_parser("validate", help="validate target compatibility")
    _add_contract_arguments(validate)

    register = subparsers.add_parser("register", help="register a verified local artifact")
    _add_contract_arguments(register)
    register.add_argument("--registry", default="")
    register.add_argument("--notes", default="")

    parity = subparsers.add_parser("parity", help="run adapter parity checks")
    _add_contract_arguments(parity)
    parity.add_argument("--seed", type=int, default=2026)
    parity.add_argument("--expected-observation", default="")
    parity.add_argument("--expected-action", default="")

    nominal = subparsers.add_parser("nominal", help="evaluate nominal reference behavior")
    _add_contract_arguments(nominal)
    nominal.add_argument("--preset", choices=benchmark_preset_names(), default="smoke")
    nominal.add_argument("--config", default="")
    nominal.add_argument("--axis", default=None)
    nominal.add_argument("--severity", type=float, default=0.0)
    nominal.add_argument("--n-trials", type=int, default=None)
    nominal.add_argument("--duration", type=float, default=None)
    nominal.add_argument("--master-seed", type=int, default=None)
    nominal.add_argument(
        "--scenario-profile",
        choices=["fixed_forward", "sampled_forward", "sampled_multi_axis"],
        default=None,
    )
    nominal.add_argument("--vx", type=float, default=None)
    nominal.add_argument("--vy", type=float, default=None)
    nominal.add_argument("--wz", type=float, default=None)
    nominal.add_argument("--max-vx-rmse", type=float, default=None)
    nominal.add_argument("--max-vy-rmse", type=float, default=None)
    nominal.add_argument("--max-wz-rmse", type=float, default=None)
    nominal.add_argument("--cache-dir", default="")
    nominal.add_argument("--no-cache", action="store_true")
    nominal.add_argument("--output", default="")
    nominal.add_argument("--allow-synthetic", action="store_true")

    list_parser = subparsers.add_parser("list", help="list reference-policy registry")
    list_parser.add_argument("--candidate-registry", default="")
    list_parser.add_argument("--registry", default="")
    list_parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.mode == "inspect":
            return _run_inspect(args)
        if args.mode == "validate":
            return _run_validate(args)
        if args.mode == "register":
            return _run_register(args)
        if args.mode == "parity":
            return _run_parity(args)
        if args.mode == "nominal":
            return _run_nominal(args)
        return _run_list(args)
    except (ValueError, KeyError, FileNotFoundError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

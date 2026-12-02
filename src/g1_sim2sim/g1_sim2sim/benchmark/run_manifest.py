"""Deterministic scientific run identity for Task 10 orchestration.

Scientific identity is separate from execution metadata. Output/cache
directories, timestamps, verbosity, resume state, and Git worktree status do not
change the scientific manifest digest. Behavioral source fingerprints hash the
actual relevant file bytes, including uncommitted changes.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from ..contract import G1Contract
from ..disturbances.config import DisturbanceConfig
from .ablation_config import AblationRunConfig
from .cache import (
    contract_sha256,
    disturbance_config_sha256,
    implementation_fingerprint,
    model_fingerprint,
    sha256_file,
)
from .config import canonical_sha256
from .policy_discovery import PolicyInventory, project_root
from .seed_ledger import SeedLedger

MANIFEST_SCHEMA_VERSION = "1.0"
_BEHAVIORAL_FILES = (
    "contract/schema.py",
    "sim/mujoco_env.py",
    "inference/onnx_runner.py",
    "inference/context.py",
    "inference/protocol.py",
    "disturbances/config.py",
    "disturbances/injector.py",
    "disturbances/noise.py",
    "disturbances/episode.py",
    "benchmark/config.py",
    "benchmark/ablation_config.py",
    "benchmark/evaluator.py",
    "benchmark/stats_engine.py",
    "benchmark/seed_ledger.py",
    "benchmark/cache.py",
    "benchmark/criteria.py",
    "benchmark/bisection.py",
    "adapters/contract.py",
    "adapters/mapping.py",
    "adapters/observations.py",
    "adapters/actions.py",
    "adapters/isaac_lab_adapter.py",
    "adapters/parity.py",
)


def _repo_root() -> Path:
    return project_root()


def pipeline_fingerprint() -> str:
    """Hash actual bytes of relevant behavioral sources (not Git state/docs)."""
    package_root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for relative in sorted(_BEHAVIORAL_FILES):
        path = package_root / relative
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(
            sha256_file(path).encode("ascii") if path.is_file() else b"missing"
        )
        digest.update(b"\0")
    return digest.hexdigest()


def dependency_versions() -> dict[str, str | None]:
    from importlib import metadata

    names = (
        "numpy",
        "scipy",
        "mujoco",
        "onnx",
        "onnxruntime",
        "pydantic",
        "PyYAML",
        "torch",
        "matplotlib",
    )
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


_EVALUATION_DEPENDENCIES = (
    "numpy",
    "scipy",
    "mujoco",
    "onnxruntime",
    "pydantic",
    "PyYAML",
)


def cpu_execution_settings() -> dict[str, Any]:
    return {
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "layout": "sequential_single_process",
        "onnxruntime_provider": "CPUExecutionProvider",
        "onnxruntime_intra_op_threads": 1,
        "onnxruntime_inter_op_threads": 1,
    }


def git_execution_state(
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else _repo_root()
    state: dict[str, Any] = {
        "revision": None,
        "dirty": None,
        "status_short": None,
    }
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--short"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.splitlines()
        state.update(
            {
                "revision": revision,
                "dirty": bool(status),
                "status_short": status,
            }
        )
    except (OSError, subprocess.SubprocessError):
        pass
    return state


def _sanitized_protocol(protocol: Any) -> dict[str, Any]:
    payload = protocol.model_dump(mode="json")
    payload.pop("cache_dir", None)
    payload.pop("notes", None)
    profile = payload.get("scenario_profile")
    if isinstance(profile, dict):
        profile.pop("description", None)
    tracking = payload.get("tracking_thresholds")
    if isinstance(tracking, dict):
        tracking.pop("description", None)
    return payload


def build_run_manifest(
    config: AblationRunConfig,
    inventory: PolicyInventory,
    contract: G1Contract,
    disturbance_config: DisturbanceConfig,
    scene_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    run_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build the deterministic manifest; execution metadata stays separate."""
    axis_payloads: dict[str, Any] = {}
    ledger_digests: dict[str, str] = {}
    all_dependency_versions = dependency_versions()
    evaluation_dependency_versions = {
        name: all_dependency_versions.get(name)
        for name in _EVALUATION_DEPENDENCIES
    }
    for axis_name in config.axes:
        axis_spec = disturbance_config.axis(axis_name)
        protocol = config.evaluation_protocol(axis_name)
        ledger = SeedLedger.from_protocol(protocol, axis_spec, severity=0.0)
        ledger_digests[axis_name] = ledger.ledger_sha256
        axis_payloads[axis_name] = {
            "protocol": _sanitized_protocol(protocol),
            "protocol_sha256": canonical_sha256(_sanitized_protocol(protocol)),
            "seed_ledger_sha256": ledger.ledger_sha256,
            "axis_spec_sha256": canonical_sha256(
                axis_spec.model_dump(mode="json")
            ),
        }

    scientific_identity: dict[str, Any] = {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "config": config.scientific_payload(),
        "config_sha256": config.scientific_digest(),
        "policies": inventory.manifest_payload(),
        "contract_sha256": contract_sha256(contract),
        "model_fingerprint": model_fingerprint(scene_path),
        "disturbance_config_sha256": disturbance_config_sha256(
            disturbance_config
        ),
        "axis_protocols": axis_payloads,
        "seed_ledger_digests": ledger_digests,
        "search": config.search.model_dump(mode="json"),
        "acceptance": {
            "mode": config.acceptance_mode,
            "max_fall_rate": float(config.max_fall_rate),
            "confidence": float(config.confidence),
        },
        "tracking_thresholds": (
            None
            if config.tracking_thresholds is None
            else config.tracking_thresholds.model_dump(mode="json")
        ),
        "implementation": {
            "episode_behavioral_fingerprint": implementation_fingerprint(),
            "pipeline_behavioral_fingerprint": pipeline_fingerprint(),
        },
        "environment": {
            "python_version": sys.version.split()[0],
            "python_implementation": platform.python_implementation(),
            "dependency_versions": evaluation_dependency_versions,
            "cpu_execution_settings": cpu_execution_settings(),
        },
        "expected_matrix": {
            "policy_axis_cells": config.planned_cell_count,
            "variant_axis_aggregates": config.aggregated_cell_count,
            "paired_factor_seed_axis_comparisons": config.paired_comparison_count,
            "screening_episode_workload": config.screening_episode_workload,
            "maximum_episode_workload": config.maximum_episode_workload,
        },
        "scope": config.scope,
        "profile_id": config.profile_id,
    }
    manifest_digest = canonical_sha256(scientific_identity)
    run_id = f"{config.run_id_prefix}-{config.profile_id}-{manifest_digest[:12]}"
    execution_metadata = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "profile_id": config.profile_id,
        "output_dir": None if output_dir is None else str(output_dir),
        "cache_dir": None if cache_dir is None else str(cache_dir),
        "run_dir": None if run_dir is None else str(run_dir),
        "hostname": socket.gethostname(),
        "user": getpass.getuser(),
        "platform": platform.platform(),
        "git": git_execution_state(),
        "execution_budget": config.execution_budget.model_dump(mode="json"),
        "reporting": config.reporting.model_dump(mode="json"),
        "resume_requested": bool(config.resume),
        "aggregation_methodology": config.aggregation_methodology,
        "ranking_methodology": config.ranking_methodology,
        "all_dependency_versions": all_dependency_versions,
    }
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "run_id": run_id,
        "manifest_digest": manifest_digest,
        "scientific_identity": scientific_identity,
        "execution_metadata": execution_metadata,
    }


def verify_manifest(manifest: dict[str, Any]) -> None:
    identity = manifest.get("scientific_identity")
    if not isinstance(identity, dict):
        raise ValueError("run manifest is missing scientific_identity")
    actual = canonical_sha256(identity)
    if actual != manifest.get("manifest_digest"):
        raise ValueError(
            "run manifest digest does not match its scientific identity "
            f"({actual} != {manifest.get('manifest_digest')})"
        )
    run_id = manifest.get("run_id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run manifest is missing run_id")


def write_json_atomic(path: str | Path, payload: Any) -> Path:
    output = Path(path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(
        f".{output.name}.{os.getpid()}.tmp"
    )
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)
    return output


def write_run_manifest(path: str | Path, manifest: dict[str, Any]) -> Path:
    verify_manifest(manifest)
    return write_json_atomic(path, manifest)


def load_run_manifest(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"run manifest {path} must be a JSON object")
    verify_manifest(payload)
    return payload


def write_artifact_hashes(
    paths: Iterable[str | Path],
    output_path: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> Path:
    """Hash generated artifacts; never attempts to hash the manifest itself."""
    output = Path(output_path).expanduser().resolve()
    base = Path(base_dir).expanduser().resolve() if base_dir is not None else None
    entries: dict[str, Any] = {}
    for item in sorted({Path(path).resolve() for path in paths}, key=str):
        if item == output or not item.is_file():
            continue
        try:
            key = str(item.relative_to(base)) if base is not None else str(item)
        except ValueError:
            key = str(item)
        entries[key] = {
            "sha256": sha256_file(item),
            "size_bytes": item.stat().st_size,
        }
    return write_json_atomic(
        output,
        {
            "schema_version": "1.0",
            "artifact_count": len(entries),
            "artifacts": entries,
        },
    )

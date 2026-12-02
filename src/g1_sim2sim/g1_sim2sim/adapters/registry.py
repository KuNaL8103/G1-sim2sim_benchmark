"""Machine-readable reference-policy registry for the Task 9/10 handoff.

The tracked YAML file records candidate sources, compatibility verdicts, and the
calibrated family. Local registrations of genuine external artifacts live in an
ignored JSON file next to the external weights. Task 10 can consume both without
treating an external policy as an additional LOO variant.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .contract import canonical_sha256

REGISTRY_SCHEMA_VERSION = "1.0"
_REGISTRY_RELATIVE_PATH = Path("configs/isaac_adapter/reference_registry.yaml")


def _repo_root() -> Path:
    override = os.environ.get("G1_ARTIFACTS_DIR")
    if override:
        return Path(override).expanduser().resolve().parent.parent
    for parent in (Path.cwd(), *Path.cwd().parents):
        if (parent / "artifacts" / "policies").is_dir():
            return parent
        if (parent / "src" / "g1_sim2sim").is_dir():
            return parent
    return Path(__file__).resolve().parents[4]


def default_candidate_registry_path() -> Path:
    override = os.environ.get("G1_REFERENCE_REGISTRY")
    if override:
        return Path(override).expanduser()
    try:
        from ament_index_python.packages import get_package_share_directory

        installed = (
            Path(get_package_share_directory("g1_sim2sim"))
            / _REGISTRY_RELATIVE_PATH
        )
        if installed.is_file():
            return installed
    except Exception:
        pass
    source = (
        Path(__file__).resolve().parents[2] / _REGISTRY_RELATIVE_PATH
    )
    if source.is_file():
        return source
    raise FileNotFoundError(
        "could not locate configs/isaac_adapter/reference_registry.yaml"
    )


def default_local_registry_path() -> Path:
    override = os.environ.get("G1_LOCAL_REFERENCE_REGISTRY")
    if override:
        return Path(override).expanduser()
    return _repo_root() / "artifacts" / "reference_policies" / "registry.json"


def load_candidate_registry(path: str | Path | None = None) -> dict[str, Any]:
    registry_path = (
        Path(path).expanduser()
        if path is not None
        else default_candidate_registry_path()
    )
    with registry_path.open("r", encoding="utf-8") as stream:
        payload: Any = yaml.safe_load(stream)
    if not isinstance(payload, dict):
        raise ValueError(f"reference registry {registry_path} must be a mapping")
    payload["_registry_path"] = str(registry_path)
    payload["_registry_sha256"] = canonical_sha256(
        {key: value for key, value in payload.items() if not key.startswith("_")}
    )
    return payload


def load_local_registry(path: str | Path | None = None) -> dict[str, Any]:
    registry_path = (
        Path(path).expanduser()
        if path is not None
        else default_local_registry_path()
    )
    if not registry_path.is_file():
        return {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "policies": [],
            "_registry_path": str(registry_path),
            "_registry_exists": False,
        }
    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"local reference registry {registry_path} is not an object")
    payload.setdefault("policies", [])
    payload["_registry_path"] = str(registry_path)
    payload["_registry_exists"] = True
    return payload


def register_policy(
    metadata: dict[str, Any],
    *,
    onnx_path: str | Path,
    contract_path: str | Path,
    registry_path: str | Path | None = None,
    notes: str = "",
) -> dict[str, Any]:
    """Register a verified local artifact without copying its weights."""
    path = (
        Path(registry_path).expanduser()
        if registry_path is not None
        else default_local_registry_path()
    )
    payload = load_local_registry(path)
    policies = [entry for entry in payload.get("policies", [])]
    policy_id = str(metadata["identity"]["policy_id"])
    entry = {
        "policy_id": policy_id,
        "policy_kind": "external_reference",
        "onnx_path": str(Path(onnx_path).expanduser().resolve()),
        "contract_path": str(Path(contract_path).expanduser().resolve()),
        "onnx_sha256": str(metadata["artifact_sha256"]),
        "external_contract_sha256": str(
            metadata["behavioral_fingerprint"]["external_contract_sha256"]
        ),
        "adapter_fingerprint": str(metadata["adapter_fingerprint"]),
        "compatibility_status": str(metadata["compatibility"]["status"]),
        "policy_provenance": str(
            metadata["identity"]["policy_provenance"]
        ),
        "training_backend": str(metadata["identity"]["training_backend"]),
        "source_revision": str(metadata["identity"]["source_revision"]),
        "license": str(metadata["identity"]["license"]),
        "source_robot_model": str(metadata["source_robot_model"]),
        "target_robot_model": str(metadata["target_robot_model"]),
        "source_observation_dim": int(metadata["source_observation_dim"]),
        "source_action_dim": int(metadata["source_action_dim"]),
        "control_hz": float(metadata["control_hz"]),
        "history_required": bool(metadata["history_required"]),
        "metadata": metadata,
        "registered_utc": datetime.now(timezone.utc).isoformat(),
        "notes": notes,
    }
    policies = [item for item in policies if item.get("policy_id") != policy_id]
    policies.append(entry)
    payload = {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "policies": policies,
        "_registry_path": str(path),
        "_registry_exists": True,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)
    return entry


def calibrated_family_entries(artifacts_dir: str | Path | None = None) -> list[dict[str, Any]]:
    directory = (
        Path(artifacts_dir).expanduser()
        if artifacts_dir is not None
        else _repo_root() / "artifacts" / "policies"
    )
    entries: list[dict[str, Any]] = []
    for onnx_path in sorted(directory.glob("*.onnx")):
        sidecar_path = Path(str(onnx_path) + ".meta.json")
        if not sidecar_path.is_file():
            continue
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        entries.append(
            {
                "policy_id": str(
                    sidecar.get("policy_id") or sidecar.get("policy_name", "")
                ),
                "policy_kind": "calibrated_family",
                "onnx_path": str(onnx_path.resolve()),
                "sidecar_path": str(sidecar_path.resolve()),
                "onnx_sha256": str(sidecar.get("onnx_sha256", "")),
                "variant_name": str(sidecar.get("variant_name", "")),
                "policy_seed": sidecar.get("seed"),
                "source": str(sidecar.get("source", "")),
                "engine_origin": str(sidecar.get("engine_origin", "")),
                "provenance_level": "fast_calibrated",
                "is_reinforcement_learning_policy": False,
            }
        )
    return entries


def merged_registry(
    *,
    candidate_path: str | Path | None = None,
    local_path: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
) -> dict[str, Any]:
    candidates = load_candidate_registry(candidate_path)
    local = load_local_registry(local_path)
    return {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "candidate_registry": candidates,
        "local_registry": local,
        "calibrated_family": calibrated_family_entries(artifacts_dir),
        "synthetic_fixtures": [
            {
                "fixture_id": "synthetic_adapter_fixture_v1",
                "policy_kind": "synthetic_adapter_fixture",
                "provenance_level": "synthetic_adapter_fixture",
                "training_backend": "none",
                "generation": "tests/test_09_isaac_lab_adapter.py",
                "is_reinforcement_learning_policy": False,
                "notes": (
                    "Offline adapter fixture. Never counts as genuine external "
                    "policy transfer evidence."
                ),
            }
        ],
        "task10_handoff": {
            "external_reference_is_separate_group": True,
            "external_reference_in_loo_attribution": False,
            "interfaces": [
                "g1_sim2sim.adapters.IsaacLabPolicyAdapter",
                "g1_sim2sim.benchmark.evaluate_policy_batch",
                "g1_sim2sim.benchmark.find_robustness_radius",
                "g1_sim2sim.benchmark.ResultCache",
                "g1_sim2sim.benchmark.CacheIdentityContext",
            ],
            "notes": (
                "Task 10 may include registered external policies as a separate "
                "baseline group. Do not merge their results into the five-factor "
                "LOO calibrated-family attribution."
            ),
        },
    }


__all__ = [
    "REGISTRY_SCHEMA_VERSION",
    "calibrated_family_entries",
    "default_candidate_registry_path",
    "default_local_registry_path",
    "load_candidate_registry",
    "load_local_registry",
    "merged_registry",
    "register_policy",
]

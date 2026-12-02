"""Deterministic discovery and validation of the native calibrated policy family.

Only the expected 21 native ONNX artifacts may enter the calibrated-family
matrix. External candidates remain a separate evidence group and are never
silently executed as additional LOO variants.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

from ..contract import G1Contract, PolicyMetadataSidecar, load_contract
from ..inference import OnnxPolicyRunner
from .config import canonical_sha256

CALIBRATED_GROUP = "calibrated_family"
EXTERNAL_GROUP = "external_reference"
SYNTHETIC_GROUP = "synthetic_fixture"
UNAVAILABLE_GROUP = "unavailable_reference"
GENUINE_REFERENCE_BLOCKED = "blocked_no_compatible_artifact"
GENUINE_REFERENCE_AVAILABLE = "compatible_local_artifact_detected"

def project_root() -> Path:
    """Locate the repository root for source artifacts, cwd-first.

    ``ros2 run`` may import a copied (not symlinked) package under ``install``;
    the module path alone is therefore not a reliable repository locator.
    """
    override = os.environ.get("G1_PROJECT_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    candidates: list[Path] = [Path.cwd(), *Path.cwd().parents]
    module_path = Path(__file__).resolve()
    candidates.extend([module_path, *module_path.parents])
    for candidate in candidates:
        if (
            (candidate / "artifacts" / "policies").is_dir()
            and (candidate / "src" / "g1_sim2sim").is_dir()
        ):
            return candidate
    return Path.cwd().resolve()


def _installed_share_file(relative: str) -> Path | None:
    try:
        from ament_index_python.packages import get_package_share_directory

        candidate = Path(get_package_share_directory("g1_sim2sim")) / relative
        if candidate.is_file():
            return candidate
    except Exception:
        pass
    return None


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def default_artifacts_dir() -> Path:
    override = os.environ.get("G1_ARTIFACTS_DIR")
    if override:
        return Path(override).expanduser()
    return project_root() / "artifacts" / "policies"


def default_reference_registry_path() -> Path:
    override = os.environ.get("G1_REFERENCE_REGISTRY")
    if override:
        return Path(override).expanduser()
    installed = _installed_share_file(
        str(Path("configs") / "isaac_adapter" / "reference_registry.yaml")
    )
    if installed is not None:
        return installed
    return (
        project_root()
        / "src"
        / "g1_sim2sim"
        / "configs"
        / "isaac_adapter"
        / "reference_registry.yaml"
    )


@dataclass(frozen=True, slots=True)
class PolicyArtifact:
    """One validated native policy artifact and its metadata identity."""

    variant_name: str
    policy_seed: int
    policy_id: str
    onnx_path: Path
    sidecar_path: Path
    onnx_sha256: str
    sidecar_sha256: str
    source: str
    engine_origin: str
    provenance_class: str
    description: str

    def to_manifest_payload(self) -> dict[str, Any]:
        return {
            "variant_name": self.variant_name,
            "policy_seed": int(self.policy_seed),
            "policy_id": self.policy_id,
            "onnx_sha256": self.onnx_sha256,
            "sidecar_sha256": self.sidecar_sha256,
            "source": self.source,
            "engine_origin": self.engine_origin,
            "provenance_class": self.provenance_class,
            "is_synthetic": False,
            "is_reinforcement_learning_policy": False,
            "description": self.description,
        }

    def provenance_record(self) -> dict[str, Any]:
        return {
            "engine_origin": self.engine_origin,
            "source": self.source,
            "is_calibrated": True,
            "is_reinforcement_learning_policy": False,
            "description": self.description,
            "policy_id": self.policy_id,
            "variant_name": self.variant_name,
            "policy_seed": int(self.policy_seed),
            "policy_sha256": self.onnx_sha256,
        }


@dataclass
class PolicyInventory:
    """Validated artifacts plus the explicit Task 10 experiment groups."""

    artifacts: tuple[PolicyArtifact, ...]
    registry_path: Path
    registry_sha256: str
    registry_payload: dict[str, Any]
    groups: dict[str, dict[str, Any]]
    external_reference_status: str
    _runner_cache: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def variants(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item.variant_name for item in self.artifacts))

    @property
    def policy_seeds(self) -> tuple[int, ...]:
        return tuple(sorted({item.policy_seed for item in self.artifacts}))

    def artifact(self, variant: str, seed: int) -> PolicyArtifact:
        for item in self.artifacts:
            if item.variant_name == variant and item.policy_seed == int(seed):
                return item
        raise KeyError(f"no validated policy for {variant!r} seed {seed}")

    def runner_for(
        self, artifact: PolicyArtifact, contract: G1Contract | None = None
    ) -> Any:
        key = f"{artifact.variant_name}:{artifact.policy_seed}:{artifact.onnx_sha256}"
        runner = self._runner_cache.get(key)
        if runner is None:
            runner = OnnxPolicyRunner(artifact.onnx_path, contract=contract)
            self._runner_cache[key] = runner
        return runner

    def manifest_payload(self) -> dict[str, Any]:
        return {
            "artifacts": [
                item.to_manifest_payload()
                for item in sorted(
                    self.artifacts,
                    key=lambda item: (item.variant_name, item.policy_seed),
                )
            ],
            "policy_count": len(self.artifacts),
            "variants": list(self.variants),
            "policy_seeds": list(self.policy_seeds),
            "groups": self.groups,
            "reference_registry_sha256": self.registry_sha256,
            "genuine_reference_status": self.external_reference_status,
        }


def _load_sidecar(path: Path) -> PolicyMetadataSidecar:
    try:
        return PolicyMetadataSidecar.from_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid policy sidecar {path}: {exc}") from exc


def _ensure_unique_policies(artifacts: list[PolicyArtifact]) -> None:
    ids = [item.policy_id for item in artifacts]
    if len(set(ids)) != len(ids):
        duplicates = sorted({item for item in ids if ids.count(item) > 1})
        raise ValueError(f"duplicate policy identifiers: {duplicates}")
    combinations = [(item.variant_name, item.policy_seed) for item in artifacts]
    if len(set(combinations)) != len(combinations):
        raise ValueError("duplicate variant/policy-seed combinations detected")
    hashes = [item.onnx_sha256 for item in artifacts]
    if len(set(hashes)) != len(hashes):
        raise ValueError(
            "two policy artifacts share the same ONNX SHA-256; artifact identity "
            "would be ambiguous"
        )


def _load_registry(path: Path) -> tuple[dict[str, Any], str]:
    if not path.is_file():
        raise FileNotFoundError(f"reference-policy registry not found: {path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"reference registry {path} must be a mapping")
    return payload, sha256_file(path)


def _local_reference_registry() -> dict[str, Any] | None:
    path = project_root() / "artifacts" / "reference_policies" / "registry.json"
    if not path.is_file():
        return None
    import json

    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else None


def _external_group_status(
    registry: dict[str, Any], include_external: bool
) -> tuple[dict[str, Any], str]:
    candidates = list(registry.get("candidates", []))
    local = _local_reference_registry()
    executable = [
        item.get("candidate_id")
        for item in candidates
        if str(item.get("compatibility_status", ""))
        in ("compatible", "compatible_with_explicit_adapter")
        and item.get("artifact_sha256")
    ]
    status = (
        GENUINE_REFERENCE_AVAILABLE if executable else GENUINE_REFERENCE_BLOCKED
    )
    if include_external and status == GENUINE_REFERENCE_BLOCKED:
        raise ValueError(
            "--include-external-reference was requested, but no compatible "
            "genuine external artifact is registered. Genuine external transfer "
            "remains blocked; synthetic fixtures are not a substitute."
        )
    if include_external and status == GENUINE_REFERENCE_AVAILABLE:
        raise ValueError(
            "a compatible external candidate is recorded, but external execution "
            "is not enabled in the calibrated-family orchestrator. Validate it "
            "with g1_reference and run it as a separate comparison group; do not "
            "silently fold it into the LOO matrix."
        )
    if include_external and local is None:
        raise ValueError(
            "--include-external-reference requires a validated local reference "
            "registry at artifacts/reference_policies/registry.json"
        )
    group = {
        "status": status,
        "execution_enabled": False,
        "excluded_from_calibrated_loo_attribution": True,
        "candidates_audited": len(candidates),
        "candidates_compatible": len(executable),
        "morphology_note": (
            "The strongest 23-DoF candidate uses waist yaw + wrist roll; the "
            "target uses waist yaw/roll/pitch and no wrists. Only 21 of 23 "
            "joint names match."
        ),
        "synthetic_fixtures": "excluded_by_default",
        "local_registry_present": local is not None,
    }
    return group, status


def discover_calibrated_family(
    variants: tuple[str, ...],
    policy_seeds: tuple[int, ...],
    *,
    artifacts_dir: str | Path | None = None,
    contract: G1Contract | None = None,
    registry_path: str | Path | None = None,
    include_external_reference: bool = False,
) -> PolicyInventory:
    """Validate every expected native artifact and reject ambiguous identity."""
    root = (
        Path(artifacts_dir).expanduser()
        if artifacts_dir is not None
        else default_artifacts_dir()
    )
    g1_contract = contract if contract is not None else load_contract()
    missing: list[str] = []
    artifacts: list[PolicyArtifact] = []

    for variant in variants:
        for seed in policy_seeds:
            onnx_path = root / f"{variant}_seed{int(seed)}.onnx"
            sidecar_path = Path(str(onnx_path) + ".meta.json")
            if not onnx_path.is_file():
                missing.append(str(onnx_path))
                continue
            if not sidecar_path.is_file():
                missing.append(str(sidecar_path))
                continue
            sidecar = _load_sidecar(sidecar_path)
            sidecar.validate_against(g1_contract)
            if sidecar.variant_name != variant:
                raise ValueError(
                    f"sidecar variant {sidecar.variant_name!r} does not match "
                    f"expected {variant!r}: {sidecar_path}"
                )
            if sidecar.seed != int(seed):
                raise ValueError(
                    f"sidecar seed {sidecar.seed!r} does not match expected "
                    f"{seed}: {sidecar_path}"
                )
            if sidecar.source != "fast_calibrated":
                raise ValueError(
                    f"unexpected native policy provenance {sidecar.source!r} in "
                    f"{sidecar_path}; calibrated-family discovery accepts only "
                    "fast_calibrated artifacts"
                )
            actual_sha = sha256_file(onnx_path)
            if actual_sha != sidecar.onnx_sha256:
                raise ValueError(
                    f"ONNX SHA-256 mismatch for {onnx_path}: actual {actual_sha} "
                    f"!= sidecar {sidecar.onnx_sha256}"
                )
            policy_id = sidecar.policy_id or sidecar.policy_name
            artifacts.append(
                PolicyArtifact(
                    variant_name=variant,
                    policy_seed=int(seed),
                    policy_id=str(policy_id),
                    onnx_path=onnx_path.resolve(),
                    sidecar_path=sidecar_path.resolve(),
                    onnx_sha256=actual_sha,
                    sidecar_sha256=sha256_file(sidecar_path),
                    source=sidecar.source,
                    engine_origin=sidecar.engine_origin,
                    provenance_class="fast_calibrated",
                    description=(
                        "deterministically calibrated controller represented as "
                        "an MLP and exported to ONNX; not an independently "
                        "RL-trained mjlab/Isaac Lab policy"
                    ),
                )
            )

    if missing:
        raise FileNotFoundError(
            "missing mandatory native policy artifacts:\n  " + "\n  ".join(missing)
        )

    _ensure_unique_policies(artifacts)
    ordered = tuple(
        sorted(artifacts, key=lambda item: (item.variant_name, item.policy_seed))
    )
    registry_file = (
        Path(registry_path).expanduser()
        if registry_path is not None
        else default_reference_registry_path()
    )
    registry_payload, registry_sha = _load_registry(registry_file)
    external_group, status = _external_group_status(
        registry_payload, include_external_reference
    )
    groups = {
        CALIBRATED_GROUP: {
            "status": "available",
            "policy_count": len(ordered),
            "variants": list(dict.fromkeys(item.variant_name for item in ordered)),
            "policy_seeds": sorted({item.policy_seed for item in ordered}),
            "provenance_class": "fast_calibrated",
            "is_reinforcement_learning_policy": False,
        },
        EXTERNAL_GROUP: external_group,
        SYNTHETIC_GROUP: {
            "status": "excluded_by_default",
            "reason": "synthetic fixtures are software evidence, not policies",
        },
        UNAVAILABLE_GROUP: {
            "status": "not_executable",
            "candidate_count": len(registry_payload.get("candidates", [])),
            "reason": "no compatible genuine artifact is available",
        },
    }
    return PolicyInventory(
        artifacts=ordered,
        registry_path=registry_file,
        registry_sha256=registry_sha,
        registry_payload=registry_payload,
        groups=groups,
        external_reference_status=status,
    )


def external_reference_status_rows(
    registry_payload: dict[str, Any],
) -> list[dict[str, Any]]:
    """Machine-readable audit rows; no fabricated performance metrics."""
    rows: list[dict[str, Any]] = []
    for candidate in registry_payload.get("candidates", []):
        rows.append(
            {
                "candidate_id": candidate.get("candidate_id", ""),
                "source_url": candidate.get("source_url", ""),
                "source_revision": candidate.get("source_revision", ""),
                "artifact_path": candidate.get("artifact_path", ""),
                "artifact_sha256": candidate.get("artifact_sha256") or "",
                "training_framework": candidate.get("training_framework", ""),
                "training_backend": candidate.get("training_backend", ""),
                "robot_model": candidate.get("robot_model", ""),
                "source_observation_dim": candidate.get("source_observation_dim", ""),
                "source_action_dim": candidate.get("source_action_dim", ""),
                "compatibility_status": candidate.get("compatibility_status", ""),
                "artifact_available": False,
                "upstream_artifact_recorded": bool(
                    candidate.get("artifact_sha256")
                ),
                "artifact_sha256_recorded": candidate.get("artifact_sha256") or "",
                "provenance_status": (
                    "documented_external_provenance"
                    if candidate.get("provenance_evidence")
                    else "insufficient_metadata"
                ),
                "morphology_compatibility": candidate.get(
                    "compatibility_status", ""
                ),
                "joint_compatibility": (
                    "21_of_23_names_match"
                    if candidate.get("candidate_id")
                    == "unitree_rl_lab_g1_23dof_velocity_v0"
                    else "incompatible_or_unavailable"
                ),
                "supported_axes": "",
                "evaluation_available": False,
                "blocker_reason": " | ".join(candidate.get("reasons", [])),
                "synthetic_fixture": False,
            }
        )
    return rows

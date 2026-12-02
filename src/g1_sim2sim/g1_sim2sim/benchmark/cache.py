"""SHA-256 content-addressed result cache and behavioral fingerprints.

Episode-level caching is the primary reusable layer. Batch and search summary
records are optional accelerators/audit artifacts. Cache keys cover every input
that can materially change a lockstep episode; timestamps never participate in
keys.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import mujoco
import numpy as np
import onnxruntime as ort

from ..contract import G1Contract
from ..disturbances.config import DisturbanceAxisSpec, DisturbanceConfig
from ..disturbances.episode import EpisodeResult
from .config import (
    EvaluationProtocol,
    TrackingThresholds,
    canonical_sha256,
    canonical_json,
)
from .seed_ledger import SEED_LEDGER_VERSION, TrialScenario
from .stats_engine import STATS_ENGINE_VERSION

LOGGER = logging.getLogger(__name__)
CACHE_SCHEMA_VERSION = "1.0"
BENCHMARK_IMPLEMENTATION_VERSION = "1.0"
EPISODE_RECORD_TYPE = "episode"
BATCH_RECORD_TYPE = "batch"
SEARCH_RECORD_TYPE = "search"
AGGREGATION_PROTOCOL = "mean_per_episode_rmse_valid_and_completed_v1"
SEARCH_ALGORITHM_VERSION = "grid_screened_bisection_v2"

AUDIT_COLUMNS = (
    "created_utc",
    "record_type",
    "key",
    "policy_id",
    "policy_sha256",
    "axis_name",
    "requested_severity",
    "effective_severity",
    "scenario_id",
    "seed_ledger_sha256",
    "protocol_id",
    "n_trials",
    "cache_status",
    "validity_status",
    "result_path",
)

_FILE_ATTR_RE = re.compile(
    r"<(?:include|mesh|texture|hfield)\b[^>]*\bfile=[\"']([^\"']+)[\"']",
    re.IGNORECASE,
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def contract_sha256(contract: G1Contract) -> str:
    return canonical_sha256(contract.model_dump(mode="json"))


def disturbance_config_sha256(config: DisturbanceConfig) -> str:
    return canonical_sha256(config.model_dump(mode="json"))


def axis_mapping_sha256(axis_spec: DisturbanceAxisSpec) -> str:
    return canonical_sha256(axis_spec.model_dump(mode="json"))


def model_fingerprint(scene_path: str | Path) -> str:
    """Hash the scene and every recursively referenced MJCF/asset file."""
    root = Path(scene_path).expanduser().resolve()
    if not root.is_file():
        raise FileNotFoundError(f"MuJoCo scene not found: {root}")
    digest = hashlib.sha256()
    visited: set[Path] = set()

    def visit(path: Path) -> None:
        resolved = path.resolve()
        if resolved in visited:
            return
        if not resolved.is_file():
            raise FileNotFoundError(f"referenced MJCF asset not found: {resolved}")
        visited.add(resolved)
        try:
            relative = resolved.relative_to(root.parent)
        except ValueError:
            relative = resolved
        digest.update(str(relative).encode("utf-8"))
        digest.update(b"\0")
        data = resolved.read_bytes()
        digest.update(data)
        digest.update(b"\0")
        text = data.decode("utf-8", errors="ignore")
        for match in _FILE_ATTR_RE.finditer(text):
            child = (resolved.parent / match.group(1)).resolve()
            if child.is_file():
                visit(child)

    visit(root)
    return digest.hexdigest()


def implementation_fingerprint() -> str:
    """Hash relevant behavioral source files, excluding documentation."""
    package_root = Path(__file__).resolve().parents[1]
    relative_files = (
        "contract/schema.py",
        "sim/mujoco_env.py",
        "inference/onnx_runner.py",
        "disturbances/config.py",
        "disturbances/injector.py",
        "disturbances/noise.py",
        "disturbances/episode.py",
        "benchmark/config.py",
        "benchmark/evaluator.py",
        "adapters/contract.py",
        "adapters/mapping.py",
        "adapters/observations.py",
        "adapters/actions.py",
        "adapters/isaac_lab_adapter.py",
        "adapters/parity.py",
    )
    digest = hashlib.sha256()
    for relative in sorted(relative_files):
        path = package_root / relative
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii") if path.is_file() else b"missing")
        digest.update(b"\0")
    return digest.hexdigest()


def _inference_settings() -> dict[str, Any]:
    return {
        "intra_op_num_threads": 1,
        "inter_op_num_threads": 1,
        "execution_mode": "ORT_SEQUENTIAL",
        "graph_optimization_level": "ORT_ENABLE_ALL",
        "use_deterministic_compute": True,
        "provider": "CPUExecutionProvider",
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "openblas_num_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
    }


@dataclass(slots=True)
class CacheIdentityContext:
    """Static behavioral identity for one policy/model/contract environment."""

    policy_id: str
    policy_onnx_sha256: str
    policy_sidecar_sha256: str
    contract_sha256: str
    model_fingerprint: str
    disturbance_config_sha256: str
    evaluator_fingerprint: str
    mujoco_version: str
    onnxruntime_version: str
    numpy_version: str
    inference_settings: dict[str, Any]
    # Only present for external adapted policies. Native identities omit this
    # key entirely so their Task 8 cache keys are not silently widened.
    adapter_identity: dict[str, Any] | None = None

    @classmethod
    def from_sim_runner(
        cls,
        sim: Any,
        runner: Any,
        disturbance_config: DisturbanceConfig,
    ) -> CacheIdentityContext:
        external_contract = getattr(runner, "external_contract", None)
        if external_contract is not None:
            behavioral = dict(runner.behavioral_fingerprint())
            return cls(
                policy_id=str(
                    external_contract.identity.policy_id
                ),
                policy_onnx_sha256=str(runner.onnx_sha256),
                policy_sidecar_sha256=sha256_file(runner.contract_path),
                contract_sha256=contract_sha256(sim.contract),
                model_fingerprint=model_fingerprint(sim.scene_path),
                disturbance_config_sha256=disturbance_config_sha256(
                    disturbance_config
                ),
                evaluator_fingerprint=implementation_fingerprint(),
                mujoco_version=str(mujoco.__version__),
                onnxruntime_version=str(ort.__version__),
                numpy_version=str(np.__version__),
                inference_settings=_inference_settings(),
                adapter_identity={
                    "policy_kind": "external",
                    "external_contract_sha256": external_contract.digest(),
                    "compatibility_status": runner.compatibility.status,
                    "provenance_level": (
                        external_contract.identity.policy_provenance
                    ),
                    "source_provenance_id": behavioral.get(
                        "source_provenance_id"
                    ),
                    "behavioral_fingerprint": runner.adapter_fingerprint(),
                    "behavioral_inputs": behavioral,
                },
            )

        sidecar = getattr(runner, "sidecar", None)
        if sidecar is None:
            raise ValueError(
                "cache identity requires a policy runner with validated sidecar"
            )
        onnx_path = Path(getattr(runner, "onnx_path"))
        sidecar_path = Path(getattr(runner, "sidecar_path"))
        policy_sha = str(getattr(sidecar, "onnx_sha256", "") or sha256_file(onnx_path))
        contract = getattr(runner, "contract", None) or sim.contract
        return cls(
            policy_id=str(
                getattr(sidecar, "policy_id", "")
                or getattr(sidecar, "policy_name", "unknown")
            ),
            policy_onnx_sha256=policy_sha,
            policy_sidecar_sha256=sha256_file(sidecar_path),
            contract_sha256=contract_sha256(contract),
            model_fingerprint=model_fingerprint(sim.scene_path),
            disturbance_config_sha256=disturbance_config_sha256(
                disturbance_config
            ),
            evaluator_fingerprint=implementation_fingerprint(),
            mujoco_version=str(mujoco.__version__),
            onnxruntime_version=str(ort.__version__),
            numpy_version=str(np.__version__),
            inference_settings=_inference_settings(),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "policy_id": self.policy_id,
            "policy_onnx_sha256": self.policy_onnx_sha256,
            "policy_sidecar_sha256": self.policy_sidecar_sha256,
            "contract_sha256": self.contract_sha256,
            "model_fingerprint": self.model_fingerprint,
            "disturbance_config_sha256": self.disturbance_config_sha256,
            "evaluator_fingerprint": self.evaluator_fingerprint,
            "mujoco_version": self.mujoco_version,
            "onnxruntime_version": self.onnxruntime_version,
            "numpy_version": self.numpy_version,
            "inference_settings": self.inference_settings,
        }
        if self.adapter_identity is not None:
            payload["adapter_identity"] = self.adapter_identity
        return payload


def episode_cache_config(
    context: CacheIdentityContext,
    scenario: TrialScenario,
    protocol: EvaluationProtocol,
    axis_spec: DisturbanceAxisSpec,
    effective_duration_sec: float,
    control_period_sec: float = 0.02,
) -> dict[str, Any]:
    """Canonical episode cache identity covering all material inputs.

    Deliberately excludes the full protocol digest and ``n_trials`` so a
    64-trial batch can reuse the first 20 episodes of a 20-trial batch under
    the same master seed and scenario profile.
    """
    return {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "record_type": EPISODE_RECORD_TYPE,
        "benchmark_implementation_version": BENCHMARK_IMPLEMENTATION_VERSION,
        "identity_context": context.to_dict(),
        "scenario": scenario.model_dump(mode="json"),
        "axis_mapping_sha256": axis_mapping_sha256(axis_spec),
        "axis_name": scenario.axis_name,
        "axis_unit": axis_spec.unit,
        "requested_severity": float(scenario.requested_severity),
        "effective_severity": float(scenario.effective_severity),
        "duration_sec": float(protocol.duration_sec),
        "effective_duration_sec": float(effective_duration_sec),
        "control_period_sec": float(control_period_sec),
        "scenario_profile": scenario.scenario_profile,
        "protocol_id": protocol.protocol_id,
        "protocol_version": protocol.protocol_version,
        "seed_ledger_version": SEED_LEDGER_VERSION,
    }


def batch_cache_config(
    episode_keys: Sequence[str],
    *,
    n_requested: int,
    confidence: float,
    acceptance_mode: str,
    max_fall_rate: float,
    tracking_thresholds: TrackingThresholds | None,
    protocol_sha256: str,
    seed_ledger_sha256: str,
) -> dict[str, Any]:
    return {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "record_type": BATCH_RECORD_TYPE,
        "benchmark_implementation_version": BENCHMARK_IMPLEMENTATION_VERSION,
        "episode_keys": list(episode_keys),
        "n_requested": int(n_requested),
        "confidence": float(confidence),
        "acceptance_mode": str(acceptance_mode),
        "max_fall_rate": float(max_fall_rate),
        "tracking_thresholds": (
            None
            if tracking_thresholds is None
            else tracking_thresholds.model_dump(mode="json")
        ),
        "aggregation_protocol": AGGREGATION_PROTOCOL,
        "stats_engine_version": STATS_ENGINE_VERSION,
        "protocol_sha256": protocol_sha256,
        "seed_ledger_sha256": seed_ledger_sha256,
    }


def search_cache_config(
    *,
    context: CacheIdentityContext,
    protocol: EvaluationProtocol,
    axis_spec: DisturbanceAxisSpec,
    seed_ledger_sha256: str,
    acceptance_mode: str,
    max_fall_rate: float,
    screening_points: int,
    tol: float,
    max_iterations: int,
    max_evaluations: int,
) -> dict[str, Any]:
    return {
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "record_type": SEARCH_RECORD_TYPE,
        "benchmark_implementation_version": BENCHMARK_IMPLEMENTATION_VERSION,
        "search_algorithm_version": SEARCH_ALGORITHM_VERSION,
        "identity_context": context.to_dict(),
        "protocol_sha256": protocol.digest(),
        "seed_ledger_sha256": seed_ledger_sha256,
        "axis_name": axis_spec.name,
        "axis_mapping_sha256": axis_mapping_sha256(axis_spec),
        "acceptance_mode": acceptance_mode,
        "max_fall_rate": float(max_fall_rate),
        "confidence": float(protocol.confidence),
        "screening_points": int(screening_points),
        "tol": float(tol),
        "max_iterations": int(max_iterations),
        "max_evaluations": int(max_evaluations),
        "aggregation_protocol": AGGREGATION_PROTOCOL,
        "stats_engine_version": STATS_ENGINE_VERSION,
    }


class ResultCache:
    """Atomic, integrity-checked JSON cache for episodes, batches, and searches.

    The CSV audit index is appended sequentially. Concurrent writers to the
    same cache directory are not supported in Task 8; use one process per cache
    directory or separate cache directories for parallel workers.
    """

    supports_concurrent_writes = False

    def __init__(self, cache_dir: str | Path) -> None:
        self.root = Path(cache_dir).expanduser()
        self.episodes_dir = self.root / "episodes"
        self.batches_dir = self.root / "batches"
        self.searches_dir = self.root / "searches"
        for directory in (
            self.root,
            self.episodes_dir,
            self.batches_dir,
            self.searches_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        self.audit_path = self.root / "ledger_index.csv"

    def _directory(self, record_type: str) -> Path:
        if record_type == EPISODE_RECORD_TYPE:
            return self.episodes_dir
        if record_type == BATCH_RECORD_TYPE:
            return self.batches_dir
        if record_type == SEARCH_RECORD_TYPE:
            return self.searches_dir
        raise ValueError(f"unknown cache record type {record_type!r}")

    def record_path(self, record_type: str, key: str) -> Path:
        return self._directory(record_type) / f"{key}.json"

    def get_record(self, record_type: str, key: str) -> dict[str, Any] | None:
        path = self.record_path(record_type, key)
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            LOGGER.warning("ignoring unreadable cache record %s: %s", path, exc)
            return None
        if not isinstance(payload, dict):
            LOGGER.warning("ignoring non-object cache record %s", path)
            return None
        if payload.get("cache_schema_version") != CACHE_SCHEMA_VERSION:
            LOGGER.warning("ignoring cache schema mismatch %s", path)
            return None
        if payload.get("record_type") != record_type:
            LOGGER.warning("ignoring cache record type mismatch %s", path)
            return None
        if payload.get("key") != key:
            LOGGER.warning("ignoring cache key mismatch %s", path)
            return None
        config = payload.get("config")
        result = payload.get("result")
        if not isinstance(config, dict) or not isinstance(result, dict):
            LOGGER.warning("ignoring malformed cache record %s", path)
            return None
        config_digest = canonical_sha256(config)
        if config_digest != key or payload.get("config_sha256") != config_digest:
            LOGGER.warning("ignoring cache config digest mismatch %s", path)
            return None
        result_digest = canonical_sha256(result)
        if payload.get("result_sha256") != result_digest:
            LOGGER.warning("ignoring cache result integrity mismatch %s", path)
            return None
        return {
            "config": config,
            "result": result,
            "created_utc": payload.get("created_utc"),
            "path": str(path),
        }

    def put_record(
        self,
        record_type: str,
        key: str,
        config: Mapping[str, Any],
        result: Mapping[str, Any],
    ) -> Path:
        config_payload = dict(config)
        result_payload = dict(result)
        config_digest = canonical_sha256(config_payload)
        if config_digest != key:
            raise ValueError(
                "cache key does not match canonical configuration digest"
            )
        # Validate JSON-compatibility and finiteness before writing.
        canonical_json(result_payload)
        record = {
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "record_type": record_type,
            "key": key,
            "config": config_payload,
            "config_sha256": config_digest,
            "result": result_payload,
            "result_sha256": canonical_sha256(result_payload),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }
        path = self.record_path(record_type, key)
        temporary = path.with_name(
            f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        )
        temporary.write_text(
            json.dumps(record, sort_keys=True, allow_nan=False), encoding="utf-8"
        )
        os.replace(temporary, path)
        return path

    def get_episode(self, key: str) -> EpisodeResult | None:
        record = self.get_record(EPISODE_RECORD_TYPE, key)
        if record is None:
            return None
        try:
            return EpisodeResult(**record["result"])
        except TypeError as exc:
            LOGGER.warning("ignoring incompatible episode cache result: %s", exc)
            return None

    def put_episode(
        self, key: str, config: Mapping[str, Any], episode: EpisodeResult
    ) -> Path:
        return self.put_record(
            EPISODE_RECORD_TYPE, key, config, episode.to_dict()
        )

    def get_batch(self, key: str) -> dict[str, Any] | None:
        return self.get_record(BATCH_RECORD_TYPE, key)

    def put_batch(
        self, key: str, config: Mapping[str, Any], result: Mapping[str, Any]
    ) -> Path:
        return self.put_record(BATCH_RECORD_TYPE, key, config, result)

    def get_search(self, key: str) -> dict[str, Any] | None:
        return self.get_record(SEARCH_RECORD_TYPE, key)

    def put_search(
        self, key: str, config: Mapping[str, Any], result: Mapping[str, Any]
    ) -> Path:
        return self.put_record(SEARCH_RECORD_TYPE, key, config, result)

    def has_episode(self, key: str) -> bool:
        return self.get_episode(key) is not None

    def disk_usage_bytes(self) -> int:
        return sum(
            path.stat().st_size
            for path in self.root.rglob("*")
            if path.is_file()
        )

    def record_audit(self, row: Mapping[str, Any]) -> None:
        """Append one audit row; timestamps never enter deterministic keys."""
        payload = {column: row.get(column, "") for column in AUDIT_COLUMNS}
        if not payload["created_utc"]:
            payload["created_utc"] = datetime.now(timezone.utc).isoformat()
        write_header = not self.audit_path.is_file()
        with self.audit_path.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=AUDIT_COLUMNS)
            if write_header:
                writer.writeheader()
            writer.writerow(payload)

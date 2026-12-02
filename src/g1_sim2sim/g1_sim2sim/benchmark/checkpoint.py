"""Atomic cell records and resumable run checkpoints for Task 10."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from .ablation_config import AblationRunConfig
from .config import canonical_sha256
from .run_manifest import write_json_atomic

CHECKPOINT_SCHEMA_VERSION = "1.0"
CELL_SCHEMA_VERSION = "1.0"


class CheckpointError(RuntimeError):
    """Raised when a checkpoint or cell record is incompatible or corrupt."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, order=True, slots=True)
class CellKey:
    variant: str
    policy_seed: int
    axis: str

    @property
    def cell_id(self) -> str:
        return f"{self.variant}_seed{int(self.policy_seed)}__{self.axis}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "variant": self.variant,
            "policy_seed": int(self.policy_seed),
            "axis": self.axis,
        }


def planned_cells(config: AblationRunConfig) -> tuple[CellKey, ...]:
    """Deterministic order: canonical variant, sorted seed, canonical axis."""
    return tuple(
        CellKey(variant=variant, policy_seed=seed, axis=axis)
        for variant in config.variants
        for seed in config.policy_seeds
        for axis in config.axes
    )


@dataclass(slots=True)
class CellRecord:
    run_id: str
    manifest_digest: str
    cell_id: str
    variant_name: str
    policy_seed: int
    axis_name: str
    policy_id: str
    policy_sha256: str | None
    state: str
    result: dict[str, Any] | None
    point_summaries: list[dict[str, Any]] = field(default_factory=list)
    nominal_summary: dict[str, Any] | None = None
    implementation_fingerprint: str = ""
    created_utc: str = field(default_factory=_utc_now)
    record_sha256: str = ""
    schema_version: str = CELL_SCHEMA_VERSION

    def _scientific_payload(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "variant_name": self.variant_name,
            "policy_seed": int(self.policy_seed),
            "axis_name": self.axis_name,
            "policy_id": self.policy_id,
            "policy_sha256": self.policy_sha256,
            "state": self.state,
            "result": self.result,
            "point_summaries": self.point_summaries,
            "nominal_summary": self.nominal_summary,
            "implementation_fingerprint": self.implementation_fingerprint,
        }

    def finalize(self) -> CellRecord:
        self.record_sha256 = canonical_sha256(self._scientific_payload())
        return self

    def to_dict(self) -> dict[str, Any]:
        if not self.record_sha256:
            self.finalize()
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "manifest_digest": self.manifest_digest,
            "cell": self._scientific_payload(),
            "record_sha256": self.record_sha256,
            "created_utc": self.created_utc,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CellRecord:
        if payload.get("schema_version") != CELL_SCHEMA_VERSION:
            raise CheckpointError("cell record schema version mismatch")
        body = payload.get("cell")
        if not isinstance(body, dict):
            raise CheckpointError("cell record has no cell body")
        record = cls(
            run_id=str(payload.get("run_id", "")),
            manifest_digest=str(payload.get("manifest_digest", "")),
            cell_id=str(body.get("cell_id", "")),
            variant_name=str(body.get("variant_name", "")),
            policy_seed=int(body.get("policy_seed", 0)),
            axis_name=str(body.get("axis_name", "")),
            policy_id=str(body.get("policy_id", "")),
            policy_sha256=body.get("policy_sha256"),
            state=str(body.get("state", "")),
            result=body.get("result"),
            point_summaries=list(body.get("point_summaries", [])),
            nominal_summary=body.get("nominal_summary"),
            implementation_fingerprint=str(
                body.get("implementation_fingerprint", "")
            ),
            created_utc=str(payload.get("created_utc", "")),
            record_sha256=str(payload.get("record_sha256", "")),
            schema_version=str(payload.get("schema_version", "")),
        )
        if record.record_sha256 != canonical_sha256(record._scientific_payload()):
            raise CheckpointError(
                f"cell record integrity mismatch for {record.cell_id}"
            )
        return record

    @property
    def search_status(self) -> str | None:
        if self.result is None:
            return None
        return str(self.result.get("status"))


def cell_record_path(run_dir: str | Path, cell_id: str) -> Path:
    return Path(run_dir) / "cells" / f"{cell_id}.json"


def write_cell_record(run_dir: str | Path, record: CellRecord) -> Path:
    record.finalize()
    if record.run_id == "" or record.manifest_digest == "":
        raise CheckpointError("cell record is missing run identity")
    return write_json_atomic(cell_record_path(run_dir, record.cell_id), record.to_dict())


def load_cell_record(
    run_dir: str | Path,
    cell_id: str,
    *,
    run_id: str,
    manifest_digest: str,
) -> CellRecord:
    path = cell_record_path(run_dir, cell_id)
    if not path.is_file():
        raise CheckpointError(f"completed cell record is missing: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"unreadable cell record {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise CheckpointError(f"cell record {path} is not a JSON object")
    record = CellRecord.from_dict(payload)
    if record.run_id != run_id or record.manifest_digest != manifest_digest:
        raise CheckpointError(
            f"cell record {path} belongs to a different run identity"
        )
    if record.cell_id != cell_id:
        raise CheckpointError(f"cell record {path} has cell_id {record.cell_id!r}")
    return record


def write_partial_record(run_dir: str | Path, record: CellRecord) -> Path:
    record.state = "partial"
    record.finalize()
    output = Path(run_dir) / "cells" / f"{record.cell_id}.partial.json"
    return write_json_atomic(output, record.to_dict())


@dataclass(slots=True)
class CheckpointState:
    run_id: str
    manifest_digest: str
    planned_cell_ids: tuple[str, ...]
    completed: dict[str, dict[str, Any]] = field(default_factory=dict)
    partial: dict[str, dict[str, Any]] = field(default_factory=dict)
    failed: dict[str, dict[str, Any]] = field(default_factory=dict)
    total_simulator_episodes: int = 0
    total_cache_hits: int = 0
    total_cache_misses: int = 0
    invocation_count: int = 0
    created_utc: str = field(default_factory=_utc_now)
    last_updated_utc: str = field(default_factory=_utc_now)
    last_successful_cell: str | None = None
    schema_version: str = CHECKPOINT_SCHEMA_VERSION

    @property
    def pending_cell_ids(self) -> tuple[str, ...]:
        evaluated = set(self.completed)
        return tuple(
            cell_id
            for cell_id in self.planned_cell_ids
            if cell_id not in evaluated
        )

    @property
    def complete(self) -> bool:
        return len(self.completed) == len(self.planned_cell_ids)

    @property
    def completeness(self) -> str:
        return "complete" if self.complete else "incomplete"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "manifest_digest": self.manifest_digest,
            "planned_cell_ids": list(self.planned_cell_ids),
            "completed": self.completed,
            "partial": self.partial,
            "failed": self.failed,
            "pending_cell_ids": list(self.pending_cell_ids),
            "counts": {
                "planned": len(self.planned_cell_ids),
                "completed": len(self.completed),
                "partial": len(self.partial),
                "failed": len(self.failed),
                "pending": len(self.pending_cell_ids),
            },
            "completeness": self.completeness,
            "usage": {
                "total_simulator_episodes": int(
                    self.total_simulator_episodes
                ),
                "total_cache_hits": int(self.total_cache_hits),
                "total_cache_misses": int(self.total_cache_misses),
                "invocation_count": int(self.invocation_count),
            },
            "created_utc": self.created_utc,
            "last_updated_utc": self.last_updated_utc,
            "last_successful_cell": self.last_successful_cell,
        }

    @classmethod
    def from_dict(
        cls,
        payload: dict[str, Any],
        *,
        manifest_digest: str,
        planned_cell_ids: Iterable[str],
    ) -> CheckpointState:
        if payload.get("schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise CheckpointError("checkpoint schema version mismatch")
        if payload.get("manifest_digest") != manifest_digest:
            raise CheckpointError(
                "checkpoint belongs to a different scientific run identity; "
                "refusing incompatible resume"
            )
        stored = tuple(payload.get("planned_cell_ids", []))
        expected = tuple(planned_cell_ids)
        if stored != expected:
            raise CheckpointError(
                "checkpoint planned-cell coverage does not match the selected "
                "scientific run"
            )
        usage = payload.get("usage") or {}
        return cls(
            run_id=str(payload.get("run_id", "")),
            manifest_digest=manifest_digest,
            planned_cell_ids=expected,
            completed=dict(payload.get("completed") or {}),
            partial=dict(payload.get("partial") or {}),
            failed=dict(payload.get("failed") or {}),
            total_simulator_episodes=int(
                usage.get("total_simulator_episodes", 0)
            ),
            total_cache_hits=int(usage.get("total_cache_hits", 0)),
            total_cache_misses=int(usage.get("total_cache_misses", 0)),
            invocation_count=int(usage.get("invocation_count", 0)),
            created_utc=str(payload.get("created_utc", _utc_now())),
            last_updated_utc=str(payload.get("last_updated_utc", _utc_now())),
            last_successful_cell=payload.get("last_successful_cell"),
            schema_version=str(payload.get("schema_version", "")),
        )

    def save(self, run_dir: str | Path) -> Path:
        self.last_updated_utc = _utc_now()
        return write_json_atomic(Path(run_dir) / "checkpoint.json", self.to_dict())

    def record_cell(
        self,
        record: CellRecord,
        *,
        new_episodes: int,
        cache_hits: int,
        cache_misses: int,
    ) -> None:
        self.completed[record.cell_id] = {
            "cell_id": record.cell_id,
            "variant": record.variant_name,
            "policy_seed": record.policy_seed,
            "axis": record.axis_name,
            "search_status": record.search_status,
            "record_sha256": record.record_sha256,
            "path": str(
                Path("cells") / f"{record.cell_id}.json"
            ),
            "updated_utc": _utc_now(),
        }
        self.partial.pop(record.cell_id, None)
        self.failed.pop(record.cell_id, None)
        self.total_simulator_episodes += max(0, int(new_episodes))
        self.total_cache_hits += max(0, int(cache_hits))
        self.total_cache_misses += max(0, int(cache_misses))
        self.last_successful_cell = record.cell_id

    def record_partial(
        self,
        record: CellRecord,
        *,
        reason: str,
        new_episodes: int,
        cache_hits: int,
        cache_misses: int,
    ) -> None:
        self.partial[record.cell_id] = {
            "cell_id": record.cell_id,
            "reason": reason,
            "updated_utc": _utc_now(),
        }
        self.total_simulator_episodes += max(0, int(new_episodes))
        self.total_cache_hits += max(0, int(cache_hits))
        self.total_cache_misses += max(0, int(cache_misses))

    def record_failed(self, cell_id: str, error: str) -> None:
        self.failed[cell_id] = {
            "cell_id": cell_id,
            "error": str(error),
            "updated_utc": _utc_now(),
        }


def create_checkpoint(
    run_dir: str | Path,
    *,
    run_id: str,
    manifest_digest: str,
    planned: Iterable[CellKey],
) -> CheckpointState:
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "cells").mkdir(exist_ok=True)
    (root / "ledgers").mkdir(exist_ok=True)
    state = CheckpointState(
        run_id=run_id,
        manifest_digest=manifest_digest,
        planned_cell_ids=tuple(key.cell_id for key in planned),
    )
    state.invocation_count = 1
    state.save(root)
    return state


def load_or_create_checkpoint(
    run_dir: str | Path,
    *,
    run_id: str,
    manifest_digest: str,
    planned: Iterable[CellKey],
    resume: bool,
) -> CheckpointState:
    root = Path(run_dir)
    path = root / "checkpoint.json"
    planned_ids = tuple(key.cell_id for key in planned)
    if not path.is_file():
        return create_checkpoint(
            root,
            run_id=run_id,
            manifest_digest=manifest_digest,
            planned=planned,
        )
    if not resume:
        raise CheckpointError(
            f"checkpoint already exists at {path}; pass --resume to continue "
            "or choose a new run directory"
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"unreadable checkpoint {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise CheckpointError(f"checkpoint {path} is not a JSON object")
    state = CheckpointState.from_dict(
        payload,
        manifest_digest=manifest_digest,
        planned_cell_ids=planned_ids,
    )
    if state.run_id != run_id:
        raise CheckpointError(
            f"checkpoint run_id {state.run_id!r} does not match {run_id!r}"
        )
    # Validate every claimed completed cell before skipping work.
    for cell_id in state.completed:
        load_cell_record(
            root,
            cell_id,
            run_id=run_id,
            manifest_digest=manifest_digest,
        )
    state.invocation_count += 1
    state.save(root)
    return state

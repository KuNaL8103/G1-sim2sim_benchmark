"""Grid-screened bisection robustness-radius solver.

Search happens in normalized severity ``u = (s - s_min) / (s_max - s_min)`` but
every evaluation converts back to the axis's physical units. The returned
radius is the last confirmed passing requested severity, never a midpoint.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, fields
from typing import Any, Callable

from ..disturbances.config import DisturbanceAxisSpec, DisturbanceConfig, load_disturbance_config
from ..disturbances.injector import DisturbanceInjector
from .cache import (
    CacheIdentityContext,
    ResultCache,
    canonical_sha256,
    search_cache_config,
)
from .config import EvaluationProtocol, SearchConfig
from .criteria import (
    STATUS_FAIL,
    STATUS_INDETERMINATE,
    STATUS_INVALID_BATCH,
    AcceptanceDecision,
    evaluate_acceptance,
)
from .evaluator import BatchEvaluationResult, evaluate_policy_batch
from .seed_ledger import SeedLedger

LOGGER = logging.getLogger(__name__)

BatchEvaluateFn = Callable[[float], BatchEvaluationResult]
EffectiveKeyFn = Callable[[float], str]


@dataclass(slots=True)
class ProbedPoint:
    normalized_severity: float
    requested_severity: float
    effective_severity: float
    decision: dict[str, Any]
    metrics: dict[str, Any]
    batch_result_key: str | None
    cache_hits: int
    cache_misses: int
    simulator_episodes_executed: int
    reused_effective_config: bool
    effective_key: str

    def to_dict(self) -> dict[str, Any]:
        return {
            item.name: getattr(self, item.name)
            for item in fields(self)
        }

    @property
    def accepted(self) -> bool | None:
        value = self.decision.get("accepted")
        return None if value is None else bool(value)


@dataclass(slots=True)
class BisectionResult:
    policy_id: str
    variant_name: str
    policy_seed: int | None
    policy_sha256: str | None
    policy_provenance: dict[str, Any]
    axis_name: str
    axis_unit: str
    endpoint_type: str
    acceptance_mode: str
    max_fall_rate: float
    confidence: float
    n_trials: int
    duration_sec: float
    scenario_profile: str
    seed_ledger_sha256: str
    status: str
    nominal_passed: bool
    nominal_tracking_status: str
    robustness_radius: float | None
    normalized_radius: float | None
    last_passing_severity: float | None
    first_failing_severity: float | None
    normalized_bracket_width: float | None
    upper_bound_censored: bool
    monotonicity_violated: bool
    largest_tested_passing_severity: float | None
    metrics_at_radius: dict[str, Any] | None
    nominal_metrics: dict[str, Any] | None
    probed_points: list[ProbedPoint]
    n_unique_evaluations: int
    n_refinement_iterations: int
    cache_keys: list[str]
    cache_hits: int
    cache_misses: int
    simulator_episodes_executed: int
    wall_time_sec: float
    termination_reason: str
    interpretation_notes: list[str]
    cache_hit: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = {
            item.name: getattr(self, item.name)
            for item in fields(self)
            if item.name != "probed_points"
        }
        payload["probed_points"] = [
            point.to_dict() for point in self.probed_points
        ]
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> BisectionResult:
        data = dict(payload)
        data["probed_points"] = [
            ProbedPoint(**item) for item in data.get("probed_points", [])
        ]
        return cls(**data)


class _BudgetExceeded(RuntimeError):
    pass


def _default_effective_key(
    axis_spec: DisturbanceAxisSpec,
    severity: float,
    injector: DisturbanceInjector | None,
) -> str:
    if injector is not None:
        preview = injector.preview(axis_spec.name, severity)
        params = dict(preview["effective_parameters"])
        for key in (
            "activation_time_sec",
            "first_push_time_sec",
            "first_push_delay_sec",
        ):
            params.pop(key, None)
        return canonical_sha256(
            {
                "axis_name": axis_spec.name,
                "effective_severity": preview["effective_severity"],
                "effective_parameters": params,
                "noop": preview["noop"],
            }
        )
    effective = axis_spec.quantize_severity(severity)
    return canonical_sha256(
        {"axis_name": axis_spec.name, "effective_severity": effective}
    )


def find_robustness_radius(
    sim: Any | None,
    runner: Any | None,
    axis_spec: DisturbanceAxisSpec,
    protocol: EvaluationProtocol,
    seed_ledger: SeedLedger | None = None,
    cache: ResultCache | None = None,
    *,
    search: SearchConfig | None = None,
    evaluate_batch: BatchEvaluateFn | None = None,
    effective_key_fn: EffectiveKeyFn | None = None,
    cache_context: CacheIdentityContext | None = None,
    disturbance_config: DisturbanceConfig | None = None,
) -> BisectionResult:
    """Estimate a conservative survival-robustness radius.

    The solver screens a deterministic severity grid before bisection so it
    cannot falsely claim monotonicity from only the endpoints. It preserves
    non-monotonic observations and returns the largest nominal-connected
    passing severity as the conservative radius.
    """
    if search is None:
        search = SearchConfig(
            screening_points=5,
            tol=0.05,
            max_iterations=8,
            max_evaluations=12,
        )
    if axis_spec.name != protocol.axis_name:
        raise ValueError(
            f"axis spec {axis_spec.name!r} does not match protocol "
            f"{protocol.axis_name!r}"
        )
    if disturbance_config is None:
        if sim is not None and getattr(sim, "disturbance_injector", None) is not None:
            disturbance_config = sim.disturbance_injector.config
        else:
            disturbance_config = load_disturbance_config()
    axis_spec = disturbance_config.axis(protocol.axis_name)
    severity_min = float(axis_spec.severity_min)
    severity_max = float(axis_spec.severity_max)
    span = severity_max - severity_min
    if span <= 0.0:
        raise ValueError("axis severity range must be positive")

    if seed_ledger is None:
        base_ledger = SeedLedger.from_protocol(
            protocol, axis_spec, severity=severity_min
        )
    else:
        if seed_ledger.axis_name != axis_spec.name:
            raise ValueError(
                f"seed ledger axis {seed_ledger.axis_name!r} does not match "
                f"{axis_spec.name!r}"
            )
        if len(seed_ledger) < protocol.n_trials:
            raise ValueError(
                f"seed ledger has {len(seed_ledger)} trials but protocol "
                f"requests {protocol.n_trials}"
            )
        base_ledger = seed_ledger.prefix(protocol.n_trials)

    if cache is not None and cache_context is None:
        if sim is None or runner is None:
            raise ValueError(
                "search cache requires sim/runner or an explicit cache_context"
            )
        cache_context = CacheIdentityContext.from_sim_runner(
            sim, runner, disturbance_config
        )

    search_config: dict[str, Any] | None = None
    search_key: str | None = None
    if cache is not None and cache_context is not None:
        search_config = search_cache_config(
            context=cache_context,
            protocol=protocol,
            axis_spec=axis_spec,
            seed_ledger_sha256=base_ledger.ledger_sha256,
            acceptance_mode=protocol.acceptance_mode,
            max_fall_rate=protocol.max_fall_rate,
            screening_points=search.screening_points,
            tol=search.tol,
            max_iterations=search.max_iterations,
            max_evaluations=search.max_evaluations,
        )
        search_key = canonical_sha256(search_config)
        cached_record = cache.get_search(search_key)
        if cached_record is not None:
            cached_result = BisectionResult.from_dict(cached_record["result"])
            cached_result.cache_hit = True
            cache.record_audit(
                {
                    "record_type": "search",
                    "key": search_key,
                    "policy_id": cached_result.policy_id,
                    "policy_sha256": cached_result.policy_sha256 or "",
                    "axis_name": cached_result.axis_name,
                    "requested_severity": cached_result.robustness_radius or 0.0,
                    "effective_severity": cached_result.robustness_radius or 0.0,
                    "scenario_id": "",
                    "seed_ledger_sha256": cached_result.seed_ledger_sha256,
                    "protocol_id": protocol.protocol_id,
                    "n_trials": protocol.n_trials,
                    "cache_status": "hit",
                    "validity_status": cached_result.status,
                    "result_path": cached_record.get("path", ""),
                }
            )
            return cached_result

    created_injector = False
    if sim is not None and getattr(sim, "disturbance_injector", None) is None:
        DisturbanceInjector(sim, disturbance_config)
        created_injector = True

    started = time.perf_counter()
    probed: list[ProbedPoint] = []
    evaluations: dict[str, ProbedPoint] = {}
    n_unique = 0
    cache_hits = 0
    cache_misses = 0
    simulator_episodes = 0
    iterations = 0

    def key_for(severity: float) -> str:
        if effective_key_fn is not None:
            return str(effective_key_fn(severity))
        injector = None if sim is None else sim.disturbance_injector
        return _default_effective_key(axis_spec, severity, injector)

    def evaluate_point(severity: float, normalized: float) -> ProbedPoint:
        nonlocal n_unique, cache_hits, cache_misses, simulator_episodes
        key = key_for(severity)
        prior = evaluations.get(key)
        if prior is not None:
            point = ProbedPoint(
                normalized_severity=float(normalized),
                requested_severity=float(severity),
                effective_severity=prior.effective_severity,
                decision=dict(prior.decision),
                metrics=dict(prior.metrics),
                batch_result_key=prior.batch_result_key,
                cache_hits=0,
                cache_misses=0,
                simulator_episodes_executed=0,
                reused_effective_config=True,
                effective_key=key,
            )
            probed.append(point)
            return point
        if n_unique >= search.max_evaluations:
            raise _BudgetExceeded(
                f"maximum unique severity evaluations ({search.max_evaluations}) "
                "reached"
            )
        if evaluate_batch is not None:
            batch = evaluate_batch(severity)
        else:
            point_ledger = base_ledger.with_severity(severity, axis_spec)
            point_protocol = protocol.with_overrides(
                axis_name=axis_spec.name, severity=float(severity)
            )
            batch = evaluate_policy_batch(
                sim,
                runner,
                axis_spec,
                severity,
                point_protocol,
                seed_ledger=point_ledger,
                cache=cache,
                cache_context=cache_context,
                disturbance_config=disturbance_config,
            )
        decision = evaluate_acceptance(
            batch.batch_metrics,
            protocol.max_fall_rate,
            protocol.acceptance_mode,
            protocol.tracking_thresholds,
        )
        point = ProbedPoint(
            normalized_severity=float(normalized),
            requested_severity=float(severity),
            effective_severity=float(batch.effective_severity),
            decision=decision.to_dict(),
            metrics=batch.batch_metrics.to_dict(),
            batch_result_key=batch.batch_result_key,
            cache_hits=int(batch.cache_hits),
            cache_misses=int(batch.cache_misses),
            simulator_episodes_executed=int(batch.simulator_episodes_executed),
            reused_effective_config=False,
            effective_key=key,
        )
        evaluations[key] = point
        probed.append(point)
        n_unique += 1
        cache_hits += point.cache_hits
        cache_misses += point.cache_misses
        simulator_episodes += point.simulator_episodes_executed
        return point

    def make_result(
        *,
        status: str,
        termination_reason: str,
        nominal: ProbedPoint,
        radius_point: ProbedPoint | None,
        first_fail: ProbedPoint | None,
        upper_bound_censored: bool,
        monotonicity_violated: bool,
        largest_tested_passing: float | None,
        notes: list[str],
        unresolved_upper: ProbedPoint | None = None,
        policy_batch: BatchEvaluationResult | None = None,
    ) -> BisectionResult:
        policy_id = "unknown"
        variant_name = "unknown"
        policy_seed = None
        policy_sha = None
        provenance: dict[str, Any] = {}
        if policy_batch is not None:
            policy_id = policy_batch.policy_id
            variant_name = policy_batch.variant_name
            policy_seed = policy_batch.policy_seed
            policy_sha = policy_batch.policy_sha256
            provenance = dict(policy_batch.policy_provenance)
        elif evaluations:
            first_metrics = next(iter(evaluations.values())).metrics
            policy_id = str(first_metrics.get("policy_id") or "unknown")
            variant_name = str(first_metrics.get("variant_name") or "unknown")
            policy_seed = first_metrics.get("policy_seed")
            policy_sha = first_metrics.get("policy_sha256")
            provenance = dict(first_metrics.get("policy_provenance") or {})
        radius = (
            float(radius_point.requested_severity)
            if radius_point is not None
            else None
        )
        normalized_radius = (
            float(radius_point.normalized_severity)
            if radius_point is not None
            else None
        )
        width = None
        upper_point = first_fail if first_fail is not None else unresolved_upper
        if radius_point is not None and upper_point is not None:
            width = float(
                upper_point.normalized_severity
                - radius_point.normalized_severity
            )
        nominal_metrics = nominal.metrics
        if not nominal_metrics.get("batch_valid"):
            nominal_survival_passed = False
        elif protocol.acceptance_mode == "empirical":
            nominal_rate = nominal_metrics.get("fall_rate")
            nominal_survival_passed = bool(
                nominal_rate is not None
                and nominal_rate <= protocol.max_fall_rate
            )
        else:
            nominal_high = nominal_metrics.get("wilson_ci_high")
            nominal_survival_passed = bool(
                nominal_metrics.get("wilson_applicable")
                and nominal_high is not None
                and nominal_high <= protocol.max_fall_rate
            )
        result = BisectionResult(
            policy_id=policy_id,
            variant_name=variant_name,
            policy_seed=(
                int(policy_seed) if policy_seed is not None else None
            ),
            policy_sha256=policy_sha,
            policy_provenance=provenance,
            axis_name=axis_spec.name,
            axis_unit=axis_spec.unit,
            endpoint_type=(
                "survival_and_tracking"
                if protocol.tracking_thresholds is not None
                else "survival_only"
            ),
            acceptance_mode=protocol.acceptance_mode,
            max_fall_rate=float(protocol.max_fall_rate),
            confidence=float(protocol.confidence),
            n_trials=int(protocol.n_trials),
            duration_sec=float(protocol.duration_sec),
            scenario_profile=protocol.scenario_profile.name,
            seed_ledger_sha256=base_ledger.ledger_sha256,
            status=status,
            nominal_passed=bool(nominal_survival_passed),
            nominal_tracking_status=str(
                nominal.metrics.get("tracking_status", "tracking_not_evaluated")
            ),
            robustness_radius=radius,
            normalized_radius=normalized_radius,
            last_passing_severity=radius,
            first_failing_severity=(
                float(first_fail.requested_severity)
                if first_fail is not None
                else None
            ),
            normalized_bracket_width=width,
            upper_bound_censored=bool(upper_bound_censored),
            monotonicity_violated=bool(monotonicity_violated),
            largest_tested_passing_severity=largest_tested_passing,
            metrics_at_radius=(
                dict(radius_point.metrics) if radius_point is not None else None
            ),
            nominal_metrics=dict(nominal.metrics),
            probed_points=list(probed),
            n_unique_evaluations=int(n_unique),
            n_refinement_iterations=int(iterations),
            cache_keys=[
                point.batch_result_key
                for point in probed
                if point.batch_result_key is not None
            ],
            cache_hits=int(cache_hits),
            cache_misses=int(cache_misses),
            simulator_episodes_executed=int(simulator_episodes),
            wall_time_sec=float(time.perf_counter() - started),
            termination_reason=termination_reason,
            interpretation_notes=notes,
            cache_hit=False,
        )
        if cache is not None and search_key is not None and search_config is not None:
            if result.status not in ("invalid_nominal_batch", "invalid_evaluation"):
                path = cache.put_search(
                    search_key, search_config, result.to_dict()
                )
                cache.record_audit(
                    {
                        "record_type": "search",
                        "key": search_key,
                        "policy_id": result.policy_id,
                        "policy_sha256": result.policy_sha256 or "",
                        "axis_name": result.axis_name,
                        "requested_severity": result.robustness_radius or 0.0,
                        "effective_severity": result.robustness_radius or 0.0,
                        "scenario_id": "",
                        "seed_ledger_sha256": result.seed_ledger_sha256,
                        "protocol_id": protocol.protocol_id,
                        "n_trials": protocol.n_trials,
                        "cache_status": "computed",
                        "validity_status": result.status,
                        "result_path": str(path),
                    }
                )
            else:
                cache.record_audit(
                    {
                        "record_type": "search",
                        "key": search_key,
                        "policy_id": result.policy_id,
                        "policy_sha256": result.policy_sha256 or "",
                        "axis_name": result.axis_name,
                        "requested_severity": "",
                        "effective_severity": "",
                        "scenario_id": "",
                        "seed_ledger_sha256": result.seed_ledger_sha256,
                        "protocol_id": protocol.protocol_id,
                        "n_trials": protocol.n_trials,
                        "cache_status": "not_cached_invalid",
                        "validity_status": result.status,
                        "result_path": "",
                    }
                )
        return result

    notes = [
        "The radius is the last confirmed passing requested severity; the "
        "bracket is search resolution, not a confidence interval.",
        "Finite grid screening cannot prove that no unobserved failure pocket "
        "exists between sampled severities.",
        "Selecting the best passing point from many evaluations introduces "
        "selection effects; a pointwise interval at the radius is not a "
        "simultaneous statement over the whole search.",
    ]

    try:
        nominal_point = evaluate_point(severity_min, 0.0)

        if nominal_point.decision.get("status") == STATUS_INVALID_BATCH:
            return make_result(
                status="invalid_nominal_batch",
                termination_reason="invalid_nominal_batch",
                nominal=nominal_point,
                radius_point=None,
                first_fail=None,
                upper_bound_censored=False,
                monotonicity_violated=False,
                largest_tested_passing=None,
                notes=notes
                + [
                    "Nominal batch is invalid or incomplete; no radius is "
                    "reported."
                ],
            )

        if (
            protocol.tracking_thresholds is not None
            and nominal_point.metrics.get("tracking_status")
            != "tracking_qualified"
        ):
            return make_result(
                status="nominal_tracking_failed",
                termination_reason="nominal_tracking_failed",
                nominal=nominal_point,
                radius_point=None,
                first_fail=None,
                upper_bound_censored=False,
                monotonicity_violated=False,
                largest_tested_passing=None,
                notes=notes
                + [
                    "Nominal tracking qualification failed; a locomotion "
                    "robustness radius is not claimed."
                ],
            )

        nominal_accepted = nominal_point.decision.get("accepted")
        if nominal_accepted is not True:
            status = (
                "nominal_indeterminate"
                if nominal_point.decision.get("status") == STATUS_INDETERMINATE
                else "nominal_failed"
            )
            return make_result(
                status=status,
                termination_reason=status,
                nominal=nominal_point,
                radius_point=None,
                first_fail=None,
                upper_bound_censored=False,
                monotonicity_violated=False,
                largest_tested_passing=None,
                notes=notes
                + [
                    "Nominal severity did not pass the selected acceptance "
                    "criterion. This is not a measured radius of zero."
                ],
            )

        grid = [
            index / (search.screening_points - 1)
            for index in range(search.screening_points)
        ]
        grid_points: list[ProbedPoint] = [nominal_point]
        try:
            for normalized in grid[1:]:
                severity = severity_min + normalized * span
                point = evaluate_point(severity, normalized)
                grid_points.append(point)
                if point.decision.get("status") == STATUS_INVALID_BATCH:
                    return make_result(
                        status="invalid_evaluation",
                        termination_reason="invalid_evaluation",
                        nominal=nominal_point,
                        radius_point=None,
                        first_fail=None,
                        upper_bound_censored=False,
                        monotonicity_violated=False,
                        largest_tested_passing=None,
                        notes=notes
                        + [
                            "A screening point produced an invalid batch; no "
                            "radius is reported."
                        ],
                    )
        except _BudgetExceeded:
            return make_result(
                status="budget_exhausted",
                termination_reason="max_evaluations",
                nominal=nominal_point,
                radius_point=None,
                first_fail=None,
                upper_bound_censored=False,
                monotonicity_violated=False,
                largest_tested_passing=None,
                notes=notes
                + ["Evaluation budget was exhausted during initial screening."],
            )

        accepted_flags = [point.accepted is True for point in grid_points]
        if all(accepted_flags):
            radius_point = grid_points[-1]
            largest = max(
                point.requested_severity for point in grid_points
            )
            return make_result(
                status="upper_bound_censored",
                termination_reason="upper_bound_censored",
                nominal=nominal_point,
                radius_point=radius_point,
                first_fail=None,
                upper_bound_censored=True,
                monotonicity_violated=False,
                largest_tested_passing=largest,
                notes=notes
                + [
                    "Every screened severity passed; the actual threshold "
                    "crossing was not observed within the search domain.",
                ],
            )

        first_nonpass_index = 0
        while (
            first_nonpass_index + 1 < len(grid_points)
            and grid_points[first_nonpass_index + 1].accepted is True
        ):
            first_nonpass_index += 1
        last_pass_point = grid_points[first_nonpass_index]
        first_nonpass = grid_points[first_nonpass_index + 1]
        later_passes = [
            point
            for point in grid_points[first_nonpass_index + 2 :]
            if point.accepted is True
        ]
        monotonicity_violated = bool(later_passes)
        largest_passing = max(
            point.requested_severity
            for point in grid_points
            if point.accepted is True
        )

        if first_nonpass.decision.get("status") == STATUS_INDETERMINATE:
            return make_result(
                status="indeterminate",
                termination_reason="indeterminate",
                nominal=nominal_point,
                radius_point=last_pass_point,
                first_fail=None,
                upper_bound_censored=False,
                monotonicity_violated=monotonicity_violated,
                largest_tested_passing=largest_passing,
                unresolved_upper=first_nonpass,
                notes=notes
                + [
                    "The first non-passing screened point was statistically "
                    "indeterminate, not a confirmed physical failure; the "
                    "unresolved region extends to that point."
                ],
            )

        lo_point = last_pass_point
        hi_point = first_nonpass
        termination_reason = "tolerance"
        status = "monotonic_converged"
        try:
            while (
                hi_point.normalized_severity - lo_point.normalized_severity
                > search.tol
                and iterations < search.max_iterations
            ):
                if n_unique >= search.max_evaluations:
                    termination_reason = "max_evaluations"
                    status = "budget_exhausted"
                    break
                midpoint = 0.5 * (
                    lo_point.normalized_severity
                    + hi_point.normalized_severity
                )
                severity = severity_min + midpoint * span
                point = evaluate_point(severity, midpoint)
                if point.reused_effective_config:
                    # No new physical configuration was tested at this
                    # requested severity; refinement has reached quantization
                    # resolution.
                    termination_reason = "quantized"
                    status = "quantized"
                    break
                if point.decision.get("status") == STATUS_INVALID_BATCH:
                    termination_reason = "invalid_evaluation"
                    status = "invalid_evaluation"
                    break
                if point.decision.get("status") == STATUS_INDETERMINATE:
                    termination_reason = "indeterminate"
                    status = "indeterminate"
                    break
                if point.accepted is True:
                    lo_point = point
                    largest_passing = max(
                        largest_passing, point.requested_severity
                    )
                elif point.accepted is False:
                    hi_point = point
                else:
                    termination_reason = "indeterminate"
                    status = "indeterminate"
                    break
                iterations += 1
        except _BudgetExceeded:
            termination_reason = "max_evaluations"
            status = "budget_exhausted"

        if status == "monotonic_converged":
            if (
                iterations >= search.max_iterations
                and hi_point.normalized_severity
                - lo_point.normalized_severity
                > search.tol
            ):
                termination_reason = "max_iterations"
            else:
                termination_reason = "tolerance"

        if (
            monotonicity_violated
            and status not in ("invalid_evaluation", "indeterminate")
        ):
            status = "non_monotonic"
            termination_reason = "non_monotonic"
            notes = notes + [
                "A higher screened severity passed after a lower-severity "
                "failure. The nominal-connected passing region is reported; "
                "the largest passing severity anywhere on the grid is a "
                "separate diagnostic.",
            ]

        return make_result(
            status=status,
            termination_reason=termination_reason,
            nominal=nominal_point,
            radius_point=lo_point,
            first_fail=hi_point,
            upper_bound_censored=False,
            monotonicity_violated=monotonicity_violated,
            largest_tested_passing=largest_passing,
            notes=notes,
        )
    finally:
        if created_injector and sim is not None:
            injector = sim.disturbance_injector
            if injector is not None:
                sim.detach_disturbance(injector)

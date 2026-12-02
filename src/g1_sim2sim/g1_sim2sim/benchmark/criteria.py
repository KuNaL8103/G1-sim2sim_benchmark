"""Acceptance criteria separating physical outcomes from statistical rules."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

from .config import TrackingThresholds
from .stats_engine import BatchMetrics, required_zero_fall_trials

ACCEPTANCE_EMPIRICAL = "empirical"
ACCEPTANCE_WILSON = "wilson_upper"

STATUS_PASS = "pass"
STATUS_FAIL = "fail"
STATUS_INDETERMINATE = "indeterminate"
STATUS_INVALID_BATCH = "invalid_batch"
STATUS_NOT_APPLICABLE = "statistical_criterion_not_applicable"


@dataclass(slots=True)
class AcceptanceDecision:
    status: str
    accepted: bool | None
    acceptance_mode: str
    max_fall_rate: float
    confidence: float
    fall_rate: float | None
    wilson_ci_low: float | None
    wilson_ci_high: float | None
    wilson_applicable: bool
    statistical_interpretation: str
    tracking_status: str
    tracking_qualified: bool | None
    batch_valid: bool
    acceptance_eligible: bool
    notes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            item.name: getattr(self, item.name)
            for item in fields(self)
        }


def evaluate_acceptance(
    metrics: BatchMetrics,
    max_fall_rate: float,
    mode: str = ACCEPTANCE_EMPIRICAL,
    tracking_thresholds: TrackingThresholds | None = None,
) -> AcceptanceDecision:
    """Apply the configured acceptance rule to a valid batch.

    Physical falls are valid failures. Infrastructure failures make the batch
    ineligible rather than silently reducing the denominator.
    """
    if mode not in (ACCEPTANCE_EMPIRICAL, ACCEPTANCE_WILSON):
        raise ValueError(f"unknown acceptance mode {mode!r}")
    threshold = float(max_fall_rate)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("max_fall_rate must lie in [0, 1]")

    notes: list[str] = []
    accepted: bool | None = None
    status = STATUS_INVALID_BATCH

    if not metrics.batch_valid or metrics.n_valid == 0:
        status = STATUS_INVALID_BATCH
        notes.append(
            "Batch is incomplete or contains infrastructure failures; it is "
            "not eligible for an ordinary acceptance decision."
        )
    elif tracking_thresholds is not None:
        if metrics.tracking_status == "tracking_not_qualified":
            return AcceptanceDecision(
                status=STATUS_FAIL,
                accepted=False,
                acceptance_mode=mode,
                max_fall_rate=threshold,
                confidence=metrics.confidence,
                fall_rate=metrics.fall_rate,
                wilson_ci_low=metrics.wilson_ci_low,
                wilson_ci_high=metrics.wilson_ci_high,
                wilson_applicable=metrics.wilson_applicable,
                statistical_interpretation=metrics.statistical_interpretation,
                tracking_status=metrics.tracking_status,
                tracking_qualified=False,
                batch_valid=metrics.batch_valid,
                acceptance_eligible=metrics.acceptance_eligible,
                notes=[
                    "Tracking qualification failed; survival alone is not "
                    "reported as successful locomotion."
                ],
            )
        if metrics.tracking_status != "tracking_qualified":
            return AcceptanceDecision(
                status=STATUS_INVALID_BATCH,
                accepted=None,
                acceptance_mode=mode,
                max_fall_rate=threshold,
                confidence=metrics.confidence,
                fall_rate=metrics.fall_rate,
                wilson_ci_low=metrics.wilson_ci_low,
                wilson_ci_high=metrics.wilson_ci_high,
                wilson_applicable=metrics.wilson_applicable,
                statistical_interpretation=metrics.statistical_interpretation,
                tracking_status=metrics.tracking_status,
                tracking_qualified=None,
                batch_valid=metrics.batch_valid,
                acceptance_eligible=metrics.acceptance_eligible,
                notes=["Tracking qualification was not evaluated."],
            )

    if (
        metrics.batch_valid
        and metrics.n_valid > 0
        and (
            tracking_thresholds is None
            or metrics.tracking_status == "tracking_qualified"
        )
    ):
        if mode == ACCEPTANCE_EMPIRICAL:
            accepted = bool(
                metrics.fall_rate is not None
                and metrics.fall_rate <= threshold
            )
            status = STATUS_PASS if accepted else STATUS_FAIL
            if metrics.statistical_interpretation == "deterministic_repeat_only":
                notes.append(
                    "Empirical decision is an observed engineering result over "
                    "deterministic repeats, not a population fall-probability "
                    "estimate."
                )
            elif metrics.fall_rate is not None and metrics.fall_rate <= threshold:
                notes.append(
                    "Passing the empirical threshold does not prove the true "
                    "fall probability is below the threshold."
                )
        else:
            if not metrics.wilson_applicable:
                status = STATUS_NOT_APPLICABLE
                accepted = None
                notes.append(
                    "Wilson upper-bound acceptance is not applicable to this "
                    "batch's statistical interpretation."
                )
            else:
                low = metrics.wilson_ci_low
                high = metrics.wilson_ci_high
                if high is not None and high <= threshold:
                    status = STATUS_PASS
                    accepted = True
                elif low is not None and low > threshold:
                    status = STATUS_FAIL
                    accepted = False
                else:
                    status = STATUS_INDETERMINATE
                    accepted = None
                if metrics.n_falls == 0:
                    needed = required_zero_fall_trials(
                        metrics.confidence, threshold
                    )
                    if metrics.n_valid < needed:
                        notes.append(
                            f"{metrics.n_valid} zero-fall valid trials cannot "
                            "satisfy the configured Wilson upper-bound "
                            f"criterion; at least {needed} zero-fall trials "
                            "are needed at this confidence/threshold."
                        )

    return AcceptanceDecision(
        status=status,
        accepted=accepted,
        acceptance_mode=mode,
        max_fall_rate=threshold,
        confidence=metrics.confidence,
        fall_rate=metrics.fall_rate,
        wilson_ci_low=metrics.wilson_ci_low,
        wilson_ci_high=metrics.wilson_ci_high,
        wilson_applicable=metrics.wilson_applicable,
        statistical_interpretation=metrics.statistical_interpretation,
        tracking_status=metrics.tracking_status,
        tracking_qualified=metrics.tracking_qualified,
        batch_valid=metrics.batch_valid,
        acceptance_eligible=metrics.acceptance_eligible,
        notes=notes,
    )

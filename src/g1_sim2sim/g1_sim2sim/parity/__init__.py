"""Golden-trace recording and Sim2Sim parity verification."""

from .golden_trace import (
    ParityReport,
    default_cmd_vel_schedule,
    main,
    record_mjlab_golden_trace,
    verify_sim2sim_parity,
)

__all__ = [
    "ParityReport",
    "default_cmd_vel_schedule",
    "main",
    "record_mjlab_golden_trace",
    "verify_sim2sim_parity",
]

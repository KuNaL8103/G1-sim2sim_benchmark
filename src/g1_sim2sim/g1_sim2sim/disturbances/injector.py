"""Config-driven disturbance injector for the 23-DoF G1 MuJoCo runtime.

One :class:`DisturbanceInjector` attaches to one :class:`G1MujocoSim` and owns
exactly one active evaluation axis. It snapshots every model parameter it may
mutate at construction and always applies changes relative to those nominal
snapshots, so repeated application is idempotent and clearing restores the
original values exactly.

Supported axes (see ``configs/disturbances/axes_7.yaml``):

``friction_scale``
    Sliding friction of floor and both foot geoms, scaled by ``1 - severity``.
``payload_mass_kg``
    Lumped additional torso mass plus a requested torso CoM displacement.
``push_impulse_mps``
    Seeded horizontal floating-base velocity changes (``Delta v``, m/s).
``actuator_delay_ms``
    Physics-substep FIFO command delay, quantized to 1 ms.
``obs_noise_scale``
    Seeded Gaussian noise on the 52 sensor observation dimensions.
``pd_kp_kd_drop``
    Effective PD gain scaling via a temporary frozen contract copy.
``solver_dt_scale``
    Composite timestep / solver-iteration / impratio degradation while keeping
    the 20 ms policy control period.

Severity ``0.0`` is a genuine no-op: the simulator takes its original code path
and no random numbers are consumed.
"""

from __future__ import annotations

import copy
import math
from collections import deque
from typing import Any, TYPE_CHECKING

import mujoco
import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..contract import G1Contract, compute_pd_target_torque
from .config import DisturbanceConfig, load_disturbance_config
from .noise import ObservationNoiseModel

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..sim import G1MujocoSim


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"disturbance seed must be an integer, got {seed!r}")
    value = int(seed)
    if value < 0:
        raise ValueError("disturbance seed must be non-negative")
    return value


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


class DisturbanceInjector:
    """Apply, track, and restore one evaluation disturbance on a simulator."""

    def __init__(
        self,
        sim: G1MujocoSim,
        config: DisturbanceConfig | None = None,
    ) -> None:
        self.sim = sim
        self.model = sim.model
        self.data = sim.data
        self.contract: G1Contract = sim.contract
        self.config = config if config is not None else load_disturbance_config()

        # ---- nominal model snapshots (exact restoration source) -------------
        self._nominal_geom_friction = self.model.geom_friction.copy()
        self._nominal_body_mass = self.model.body_mass.copy()
        self._nominal_body_ipos = self.model.body_ipos.copy()
        self._nominal_body_inertia = self.model.body_inertia.copy()
        self._nominal_body_iquat = self.model.body_iquat.copy()
        self._nominal_timestep = float(self.model.opt.timestep)
        self._nominal_iterations = int(self.model.opt.iterations)
        self._nominal_impratio = float(self.model.opt.impratio)
        self._nominal_decimation = int(self.contract.decimation)
        self._nominal_control_period = (
            self._nominal_timestep * self._nominal_decimation
        )
        self._nominal_total_mass = float(np.sum(self.model.body_mass))
        self._nominal_kp = np.asarray(
            [joint.kp for joint in self.contract.joints], dtype=np.float64
        )
        self._nominal_kd = np.asarray(
            [joint.kd for joint in self.contract.joints], dtype=np.float64
        )
        self._nominal_tau_limit = np.asarray(
            [joint.tau_limit for joint in self.contract.joints], dtype=np.float64
        )

        # ---- resolve actual MJCF objects from configured names -------------
        payload_spec = self.config.axis("payload_mass_kg")
        torso_name = str(payload_spec.parameters["target_body"])
        self._torso_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, torso_name
        )
        if self._torso_id < 0:
            raise ValueError(f"MJCF is missing torso body {torso_name!r}")

        friction_spec = self.config.axis("friction_scale")
        self._friction_geom_names = tuple(
            str(name) for name in friction_spec.parameters["target_geoms"]
        )
        self._friction_component = int(
            friction_spec.parameters["friction_component"]
        )
        self._friction_geom_ids = tuple(
            self._require_geom(name) for name in self._friction_geom_names
        )

        self._free_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "pelvis_freejoint"
        )
        if self._free_joint_id < 0:
            raise ValueError("MJCF is missing joint 'pelvis_freejoint'")
        if int(self.model.jnt_type[self._free_joint_id]) != int(
            mujoco.mjtJoint.mjJNT_FREE
        ):
            raise ValueError("pelvis_freejoint is not a free joint")
        self._base_qvel_address = int(
            self.model.jnt_dofadr[self._free_joint_id]
        )
        self._base_translational_qvel = slice(
            self._base_qvel_address, self._base_qvel_address + 3
        )
        self._base_horizontal_qvel = slice(
            self._base_qvel_address, self._base_qvel_address + 2
        )
        self._base_rotational_qvel = slice(
            self._base_qvel_address + 3, self._base_qvel_address + 6
        )
        if self._base_qvel_address + 6 > self.model.nv:
            raise ValueError("free-joint velocity indices exceed model.nv")

        # ---- transient/injector state --------------------------------------
        self._active_axis: str | None = None
        self._severity = 0.0
        self._effective_severity = 0.0
        self._seed = 0
        self._revision = 0
        self._effective_parameters: dict[str, Any] = {}
        self._is_noop = True
        self._model_fields_mutated = False
        self._payload_mutated = False

        self._delay_substeps = 0
        self._delay_buffer: deque[NDArray[np.float32]] = deque()
        self._last_requested_action: NDArray[np.float32] | None = None
        self._last_applied_action: NDArray[np.float32] | None = None

        self._push_rng: np.random.Generator | None = None
        self._next_push_time = math.inf
        self._push_interval = 0.0
        self._push_events: list[dict[str, Any]] = []
        self._pushes_applied = 0

        self._noise: ObservationNoiseModel | None = None
        self._effective_contract: G1Contract | None = None
        self._effective_kp = self._nominal_kp.copy()
        self._effective_kd = self._nominal_kd.copy()
        self._effective_decimation = self._nominal_decimation
        self._effective_timestep = self._nominal_timestep
        self._effective_iterations = self._nominal_iterations
        self._effective_impratio = self._nominal_impratio

        sim.attach_disturbance(self)

    def _require_geom(self, name: str) -> int:
        geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, name
        )
        if geom_id < 0:
            raise ValueError(f"MJCF is missing geom {name!r}")
        return geom_id

    # ------------------------------------------------------------------
    # Public state
    # ------------------------------------------------------------------
    @property
    def active_axis(self) -> str | None:
        return self._active_axis

    @property
    def severity(self) -> float:
        return float(self._severity)

    @property
    def effective_severity(self) -> float:
        return float(self._effective_severity)

    @property
    def is_noop(self) -> bool:
        return self._is_noop

    @property
    def nominal_decimation(self) -> int:
        return self._nominal_decimation

    @property
    def effective_decimation(self) -> int:
        """Physics substeps per 20 ms policy step for the active axis."""
        if self._active_axis == "solver_dt_scale" and not self._is_noop:
            return int(self._effective_decimation)
        return int(self._nominal_decimation)

    @property
    def effective_timestep(self) -> float:
        if self._active_axis == "solver_dt_scale" and not self._is_noop:
            return float(self._effective_timestep)
        return float(self._nominal_timestep)

    @property
    def last_requested_action(self) -> NDArray[np.float32] | None:
        if self._last_requested_action is None:
            return None
        return self._last_requested_action.copy()

    @property
    def last_applied_action(self) -> NDArray[np.float32] | None:
        if self._last_applied_action is None:
            return None
        return self._last_applied_action.copy()

    @property
    def effective_kp(self) -> NDArray[np.float64]:
        return self._effective_kp.copy()

    @property
    def effective_kd(self) -> NDArray[np.float64]:
        return self._effective_kd.copy()

    @property
    def last_observation_noise_draw(self) -> NDArray[np.float32] | None:
        if self._noise is None:
            return None
        return self._noise.last_draw.copy()

    @property
    def friction_geom_ids(self) -> tuple[int, ...]:
        return self._friction_geom_ids

    @property
    def torso_body_id(self) -> int:
        return self._torso_id

    @property
    def nominal_geom_friction(self) -> NDArray[np.float64]:
        return self._nominal_geom_friction.copy()

    @property
    def nominal_body_mass(self) -> NDArray[np.float64]:
        return self._nominal_body_mass.copy()

    @property
    def nominal_body_ipos(self) -> NDArray[np.float64]:
        return self._nominal_body_ipos.copy()

    @property
    def nominal_total_mass(self) -> float:
        return self._nominal_total_mass

    @property
    def push_events(self) -> list[dict[str, Any]]:
        return copy.deepcopy(self._push_events)

    # ------------------------------------------------------------------
    # Apply / clear / reset
    # ------------------------------------------------------------------
    def preview(
        self, axis_name: str, severity: float
    ) -> dict[str, Any]:
        """Compute effective parameters without mutating the simulator.

        Useful for search-level severity quantization/deduplication and
        telemetry previews.
        """
        spec = self.config.axis(axis_name)
        requested = spec.validate_severity(severity)
        effective = spec.quantize_severity(requested)
        plan = self._build_plan(axis_name, requested, effective, 0)
        return _json_safe(
            {
                "axis": axis_name,
                "requested_severity": float(requested),
                "effective_severity": float(effective),
                "effective_parameters": plan["parameters"],
                "noop": bool(plan["noop"]),
            }
        )

    def apply(
        self,
        axis_name: str,
        severity: float,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Apply one axis, replacing any previously active axis.

        Validation and effective-parameter computation happen before the
        currently active disturbance is cleared, so an invalid request cannot
        leave the simulator partially mutated.
        """
        spec = self.config.axis(axis_name)  # raises KeyError for unknown axes
        requested = spec.validate_severity(severity)
        effective = spec.quantize_severity(requested)
        resolved_seed = _validate_seed(seed)
        plan = self._build_plan(axis_name, requested, effective, resolved_seed)

        self.clear_disturbances()
        try:
            self._activate(plan)
        except Exception:
            self.clear_disturbances()
            raise
        self._revision += 1
        return self.get_active_disturbance()

    def clear_disturbances(self) -> dict[str, Any]:
        """Restore nominal parameters and clear all episode-dependent state.

        Clearing parameter changes cannot undo physical displacement the robot
        has already experienced; use :meth:`G1MujocoSim.reset` for a pose reset.
        """
        self._restore_nominal_model()
        self._active_axis = None
        self._severity = 0.0
        self._effective_severity = 0.0
        self._seed = 0
        self._effective_parameters = {}
        self._is_noop = True

        self._delay_substeps = 0
        self._delay_buffer.clear()
        self._last_requested_action = None
        self._last_applied_action = None

        self._push_rng = None
        self._next_push_time = math.inf
        self._push_interval = 0.0
        self._push_events.clear()
        self._pushes_applied = 0

        self._noise = None
        self._effective_contract = None
        self._effective_kp = self._nominal_kp.copy()
        self._effective_kd = self._nominal_kd.copy()
        self._effective_decimation = self._nominal_decimation
        self._effective_timestep = self._nominal_timestep
        self._effective_iterations = self._nominal_iterations
        self._effective_impratio = self._nominal_impratio
        return self.get_active_disturbance()

    def reset(self, seed: int = 0) -> dict[str, Any]:
        """Clear disturbance state and restart with a fresh episode seed."""
        self.clear_disturbances()
        self._seed = _validate_seed(seed)
        self._revision += 1
        return self.get_active_disturbance()

    def _set_const_preserving_state(self) -> None:
        """Recompute model constants without disturbing the live simulation.

        MuJoCo 4.0's ``mj_setConst`` copies ``model.qpos0`` into
        ``data.qpos``. That is useful during reset but unacceptable for a live
        payload change, so the current pose, velocity, control, and time are
        saved and restored around the constant refresh.
        """
        qpos = self.data.qpos.copy()
        qvel = self.data.qvel.copy()
        ctrl = self.data.ctrl.copy()
        sim_time = float(self.data.time)
        mujoco.mj_setConst(self.model, self.data)
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        self.data.ctrl[:] = ctrl
        self.data.time = sim_time
        # A numerical-failure cleanup may restore a non-finite state; do not
        # mask the original failure by forcing a forward call on it.
        if np.all(np.isfinite(qpos)) and np.all(np.isfinite(qvel)):
            mujoco.mj_forward(self.model, self.data)

    def _restore_nominal_model(self) -> None:
        if not self._model_fields_mutated:
            return
        self.model.geom_friction[:] = self._nominal_geom_friction
        self.model.body_mass[:] = self._nominal_body_mass
        self.model.body_ipos[:] = self._nominal_body_ipos
        self.model.body_inertia[:] = self._nominal_body_inertia
        self.model.body_iquat[:] = self._nominal_body_iquat
        self.model.opt.timestep = self._nominal_timestep
        self.model.opt.iterations = self._nominal_iterations
        self.model.opt.impratio = self._nominal_impratio
        if self._payload_mutated:
            self._set_const_preserving_state()
        self._payload_mutated = False
        self._model_fields_mutated = False

    # ------------------------------------------------------------------
    # Plan construction (no mutation)
    # ------------------------------------------------------------------
    def _build_plan(
        self,
        axis_name: str,
        requested: float,
        effective: float,
        seed: int,
    ) -> dict[str, Any]:
        spec = self.config.axis(axis_name)
        mapping = spec.mapping
        plan: dict[str, Any] = {
            "axis": axis_name,
            "requested": float(requested),
            "effective": float(effective),
            "seed": int(seed),
            "noop": True,
            "parameters": {},
        }

        if axis_name == "friction_scale":
            multiplier = float(mapping["multiplier_at_zero"]) + float(
                mapping["multiplier_per_severity"]
            ) * effective
            if not math.isfinite(multiplier) or multiplier <= 0.0:
                raise ValueError("effective friction multiplier must be positive")
            nominal_values = {
                name: float(
                    self._nominal_geom_friction[geom_id, self._friction_component]
                )
                for name, geom_id in zip(
                    self._friction_geom_names, self._friction_geom_ids
                )
            }
            effective_values = {
                name: float(value * multiplier)
                for name, value in nominal_values.items()
            }
            floor_name = (
                "floor"
                if "floor" in nominal_values
                else self._friction_geom_names[0]
            )
            floor_nominal = nominal_values[floor_name]
            floor_effective = effective_values[floor_name]
            contact_nominal = {
                name: 0.5 * (floor_nominal + value)
                for name, value in nominal_values.items()
                if name != floor_name
            }
            contact_effective = {
                name: 0.5 * (floor_effective + value)
                for name, value in effective_values.items()
                if name != floor_name
            }
            plan["parameters"] = {
                "friction_multiplier": multiplier,
                "friction_component": int(self._friction_component),
                "friction_component_name": str(
                    spec.parameters.get("friction_component_name", "sliding")
                ),
                "target_geoms": list(self._friction_geom_names),
                "target_geom_ids": list(self._friction_geom_ids),
                "nominal_sliding_friction": nominal_values,
                "effective_sliding_friction": effective_values,
                "nominal_contact_sliding_friction": contact_nominal,
                "effective_contact_sliding_friction": contact_effective,
                "mixing": str(
                    spec.parameters.get("mixing", "mujoco_default_average")
                ),
                "torsional_rolling_friction_unchanged": True,
            }
            plan["noop"] = multiplier == 1.0

        elif axis_name == "payload_mass_kg":
            added_mass = float(mapping["mass_offset_kg"]) + float(
                mapping["mass_slope_kg_per_unit"]
            ) * effective
            if not math.isfinite(added_mass) or added_mass < 0.0:
                raise ValueError("effective payload mass must be finite and >= 0")
            shift = added_mass * np.array(
                [
                    float(mapping["com_x_m_per_kg"]),
                    float(mapping["com_y_m_per_kg"]),
                    float(mapping["com_z_m_per_kg"]),
                ],
                dtype=np.float64,
            )
            nominal_torso_mass = float(
                self._nominal_body_mass[self._torso_id]
            )
            nominal_ipos = self._nominal_body_ipos[self._torso_id].copy()
            nominal_inertia = self._nominal_body_inertia[self._torso_id].copy()
            new_mass = nominal_torso_mass + added_mass
            if new_mass <= 0.0:
                raise ValueError("effective torso mass must be positive")
            new_ipos = nominal_ipos + shift
            # Diagonal part of the parallel-axis tensor for the combined mass
            # translated from the nominal CoM to the new CoM. Products of
            # inertia are omitted because MuJoCo stores a diagonal inertia.
            parallel = np.array(
                [
                    shift[1] ** 2 + shift[2] ** 2,
                    shift[0] ** 2 + shift[2] ** 2,
                    shift[0] ** 2 + shift[1] ** 2,
                ],
                dtype=np.float64,
            )
            new_inertia = nominal_inertia + new_mass * parallel
            if np.any(new_inertia <= 0.0) or not np.all(np.isfinite(new_inertia)):
                raise ValueError("effective torso inertia must be positive")
            plan["parameters"] = {
                "added_mass_kg": added_mass,
                "target_body": str(spec.parameters["target_body"]),
                "target_body_id": int(self._torso_id),
                "nominal_body_mass_kg": nominal_torso_mass,
                "effective_body_mass_kg": float(new_mass),
                "nominal_total_mass_kg": float(self._nominal_total_mass),
                "effective_total_mass_kg": float(
                    self._nominal_total_mass + added_mass
                ),
                "com_offset_m": shift.tolist(),
                "nominal_body_ipos": nominal_ipos.tolist(),
                "effective_body_ipos": new_ipos.tolist(),
                "nominal_body_inertia": nominal_inertia.tolist(),
                "effective_body_inertia": new_inertia.tolist(),
                "inertia_model": str(
                    spec.parameters.get(
                        "inertia_model", "diagonal_parallel_axis_equivalent"
                    )
                ),
            }
            plan["payload_arrays"] = (new_mass, new_ipos, new_inertia)
            plan["noop"] = added_mass == 0.0

        elif axis_name == "push_impulse_mps":
            first_push = float(mapping["first_push_sec"])
            interval = float(mapping["interval_sec"])
            if first_push <= 0.0 or interval <= 0.0:
                raise ValueError("push timing parameters must be positive")
            anchor = float(self.data.time)
            plan["parameters"] = {
                "delta_v_mps": float(effective),
                "activation_time_sec": anchor,
                "first_push_time_sec": anchor + first_push,
                "first_push_delay_sec": first_push,
                "interval_sec": interval,
                "direction_frame": str(
                    spec.parameters.get("direction_frame", "world_horizontal_xy")
                ),
                "affected_velocity": str(
                    spec.parameters.get(
                        "affected_velocity", "free_joint_translational_xy"
                    )
                ),
            }
            plan["push_anchor"] = anchor
            plan["noop"] = effective == 0.0

        elif axis_name == "actuator_delay_ms":
            milliseconds_per_substep = float(
                mapping["milliseconds_per_substep"]
            )
            if milliseconds_per_substep <= 0.0:
                raise ValueError("milliseconds_per_substep must be positive")
            substeps = int(
                math.floor(effective / milliseconds_per_substep + 0.5)
            )
            if substeps < 0:
                raise ValueError("effective delay must be non-negative")
            effective_ms = substeps * milliseconds_per_substep
            plan["parameters"] = {
                "requested_delay_ms": float(requested),
                "quantized_delay_ms": float(effective),
                "effective_delay_ms": float(effective_ms),
                "delay_substeps": int(substeps),
                "milliseconds_per_substep": milliseconds_per_substep,
                "initial_action": str(
                    spec.parameters.get("initial_action", "zero")
                ),
                "delay_scope": str(
                    spec.parameters.get("delay_scope", "physics_substep")
                ),
            }
            plan["delay_substeps"] = substeps
            plan["noop"] = substeps == 0

        elif axis_name == "obs_noise_scale":
            base_std = mapping["base_std"]
            noise = ObservationNoiseModel(
                self.contract,
                base_std,
                seed=seed,
                severity=effective,
            )
            plan["parameters"] = noise.to_telemetry()
            plan["noise"] = noise
            plan["noop"] = not noise.active

        elif axis_name == "pd_kp_kd_drop":
            kp_scale = float(mapping["kp_offset"]) + float(
                mapping["kp_slope"]
            ) * effective
            kd_scale = float(mapping["kd_offset"]) + float(
                mapping["kd_slope"]
            ) * effective
            if kp_scale <= 0.0 or kd_scale <= 0.0:
                raise ValueError("effective PD gain scales must be positive")
            effective_kp = self._nominal_kp * kp_scale
            effective_kd = self._nominal_kd * kd_scale
            joints = tuple(
                joint.model_copy(
                    update={
                        "kp": float(effective_kp[index]),
                        "kd": float(effective_kd[index]),
                    }
                )
                for index, joint in enumerate(self.contract.joints)
            )
            effective_contract = self.contract.model_copy(
                update={"joints": joints}
            )
            plan["parameters"] = {
                "kp_scale": kp_scale,
                "kd_scale": kd_scale,
                "nominal_kp": self._nominal_kp.tolist(),
                "nominal_kd": self._nominal_kd.tolist(),
                "effective_kp": effective_kp.tolist(),
                "effective_kd": effective_kd.tolist(),
                "action_scale": float(self.contract.action_scale),
                "torque_limits": self._nominal_tau_limit.tolist(),
            }
            plan["effective_kp"] = effective_kp
            plan["effective_kd"] = effective_kd
            plan["effective_contract"] = effective_contract
            plan["noop"] = kp_scale == 1.0 and kd_scale == 1.0

        elif axis_name == "solver_dt_scale":
            requested_dt = self._nominal_timestep * (
                float(mapping["timestep_offset"])
                + float(mapping["timestep_slope"]) * effective
            )
            if not math.isfinite(requested_dt) or requested_dt <= 0.0:
                raise ValueError("effective timestep must be finite and positive")
            if requested_dt > 5.0 * self._nominal_timestep + 1e-12:
                raise ValueError(
                    "solver_dt_scale must stay within 1 ms .. 5 ms "
                    f"(requested {requested_dt} s)"
                )
            decimation = max(
                1,
                int(round(self._nominal_control_period / requested_dt)),
            )
            effective_dt = self._nominal_control_period / decimation
            divisor = (
                float(mapping["iterations_divisor_offset"])
                + float(mapping["iterations_divisor_slope"]) * effective
            )
            if divisor <= 0.0:
                raise ValueError("solver iteration divisor must be positive")
            iterations = max(
                int(mapping["iterations_min"]),
                int(self._nominal_iterations / divisor),
            )
            impratio_scale = float(mapping["impratio_offset"]) + float(
                mapping["impratio_slope"]
            ) * effective
            impratio = max(
                float(mapping["impratio_min"]),
                self._nominal_impratio * impratio_scale,
            )
            if not math.isfinite(effective_dt) or effective_dt <= 0.0:
                raise ValueError("effective timestep must be finite and positive")
            if iterations < 1 or not math.isfinite(impratio) or impratio <= 0.0:
                raise ValueError("effective solver settings are invalid")
            plan["parameters"] = {
                "requested_timestep_sec": float(requested_dt),
                "effective_timestep_sec": float(effective_dt),
                "effective_decimation": int(decimation),
                "policy_period_sec": float(
                    effective_dt * decimation
                ),
                "nominal_timestep_sec": float(self._nominal_timestep),
                "nominal_decimation": int(self._nominal_decimation),
                "nominal_iterations": int(self._nominal_iterations),
                "effective_iterations": int(iterations),
                "nominal_impratio": float(self._nominal_impratio),
                "effective_impratio": float(impratio),
                "impratio_scale": float(impratio_scale),
                "composite_axis": True,
            }
            plan["solver_values"] = {
                "timestep": float(effective_dt),
                "iterations": int(iterations),
                "impratio": float(impratio),
                "decimation": int(decimation),
            }
            plan["noop"] = (
                abs(effective_dt - self._nominal_timestep) <= 1e-15
                and decimation == self._nominal_decimation
                and iterations == self._nominal_iterations
                and abs(impratio - self._nominal_impratio) <= 1e-12
            )
        else:  # pragma: no cover - schema validation prevents this
            raise ValueError(f"unsupported disturbance axis {axis_name!r}")

        return plan

    def _activate(self, plan: dict[str, Any]) -> None:
        axis_name = str(plan["axis"])
        self._active_axis = axis_name
        self._severity = float(plan["requested"])
        self._effective_severity = float(plan["effective"])
        self._seed = int(plan["seed"])
        self._effective_parameters = _json_safe(plan["parameters"])
        self._is_noop = bool(plan["noop"])

        if axis_name == "friction_scale":
            parameters = plan["parameters"]
            effective_values = parameters["effective_sliding_friction"]
            for name, geom_id in zip(
                self._friction_geom_names, self._friction_geom_ids
            ):
                self.model.geom_friction[geom_id, self._friction_component] = (
                    float(effective_values[name])
                )
            self._model_fields_mutated = True

        elif axis_name == "payload_mass_kg":
            new_mass, new_ipos, new_inertia = plan["payload_arrays"]
            self.model.body_mass[self._torso_id] = float(new_mass)
            self.model.body_ipos[self._torso_id] = new_ipos
            self.model.body_inertia[self._torso_id] = new_inertia
            self._model_fields_mutated = True
            self._payload_mutated = True
            self._set_const_preserving_state()

        elif axis_name == "push_impulse_mps":
            self._push_rng = np.random.default_rng(self._seed)
            self._next_push_time = float(
                plan["parameters"]["first_push_time_sec"]
            )
            self._push_interval = float(plan["parameters"]["interval_sec"])

        elif axis_name == "actuator_delay_ms":
            self._delay_substeps = int(plan["delay_substeps"])
            self._delay_buffer = deque(
                np.zeros(self.contract.num_joints, dtype=np.float32)
                for _ in range(self._delay_substeps)
            )
            self._last_requested_action = None
            self._last_applied_action = None

        elif axis_name == "obs_noise_scale":
            self._noise = plan["noise"]

        elif axis_name == "pd_kp_kd_drop":
            self._effective_kp = np.asarray(
                plan["effective_kp"], dtype=np.float64
            ).copy()
            self._effective_kd = np.asarray(
                plan["effective_kd"], dtype=np.float64
            ).copy()
            self._effective_contract = plan["effective_contract"]

        elif axis_name == "solver_dt_scale":
            values = plan["solver_values"]
            self._effective_timestep = float(values["timestep"])
            self._effective_iterations = int(values["iterations"])
            self._effective_impratio = float(values["impratio"])
            self._effective_decimation = int(values["decimation"])
            self.model.opt.timestep = self._effective_timestep
            self.model.opt.iterations = self._effective_iterations
            self.model.opt.impratio = self._effective_impratio
            self._model_fields_mutated = True

    # ------------------------------------------------------------------
    # Physics hooks
    # ------------------------------------------------------------------
    def transform_action(
        self, raw_action: ArrayLike
    ) -> NDArray[np.float32]:
        """Apply the substep delay FIFO to one held policy action.

        The returned action is what the PD law should use on this physics
        substep. ``prev_action``/observation semantics are not changed by this
        method; the caller continues to use the requested policy action there.
        """
        action = np.asarray(raw_action, dtype=np.float32).reshape(-1)
        if action.shape != (self.contract.num_joints,):
            raise ValueError(
                f"raw_action must have shape ({self.contract.num_joints},), "
                f"got {action.shape}"
            )
        if not np.all(np.isfinite(action)):
            raise ValueError("raw_action contains non-finite values")

        self._last_requested_action = action.copy()
        if self._active_axis != "actuator_delay_ms" or self._is_noop:
            self._last_applied_action = self._last_requested_action
            return action

        self._delay_buffer.append(action.copy())
        delayed = self._delay_buffer.popleft()
        self._last_applied_action = delayed.copy()
        return delayed

    def compute_torque(
        self,
        q: ArrayLike,
        dq: ArrayLike,
        action: ArrayLike,
    ) -> NDArray[np.float32]:
        """Compute the clipped contract PD torque with current effective gains."""
        contract = self.contract
        if (
            self._active_axis == "pd_kp_kd_drop"
            and not self._is_noop
            and self._effective_contract is not None
        ):
            contract = self._effective_contract
        return compute_pd_target_torque(q, dq, action, contract=contract)

    def before_physics_substep(self) -> bool:
        """Apply any push events due at the current simulation time.

        Returns ``True`` if at least one event was applied. The method is a
        no-op for every non-push axis and for severity zero.
        """
        if self._active_axis != "push_impulse_mps" or self._is_noop:
            return False
        if self._push_rng is None:
            raise RuntimeError("push axis is active but its RNG is not initialized")
        now = float(self.data.time)
        if now + 1e-12 < self._next_push_time:
            return False

        applied = False
        guard = 0
        while self._next_push_time <= now + 1e-12:
            guard += 1
            if guard > 10_000:
                raise RuntimeError("push schedule advanced too many events")
            angle = float(self._push_rng.uniform(0.0, 2.0 * math.pi))
            direction = np.array(
                [math.cos(angle), math.sin(angle)], dtype=np.float64
            )
            delta_v = float(self._effective_severity) * direction
            before = np.asarray(
                self.data.qvel[self._base_horizontal_qvel], dtype=np.float64
            ).copy()
            self.data.qvel[self._base_horizontal_qvel] += delta_v
            after = np.asarray(
                self.data.qvel[self._base_horizontal_qvel], dtype=np.float64
            ).copy()
            event = {
                "scheduled_time_sec": float(self._next_push_time),
                "applied_time_sec": now,
                "direction_xy": direction.tolist(),
                "delta_v_mps": delta_v.tolist(),
                "magnitude_mps": float(self._effective_severity),
                "qvel_xy_before": before.tolist(),
                "qvel_xy_after": after.tolist(),
            }
            self._push_events.append(event)
            self._pushes_applied += 1
            applied = True
            self._next_push_time += self._push_interval
        return applied

    def transform_observation(
        self, observation: ArrayLike
    ) -> NDArray[np.float32]:
        """Apply observation noise, if this is the active axis.

        The input is never mutated. Non-noise axes return the observation
        unchanged; the zero-severity noise path returns a copy without
        consuming random numbers.
        """
        if self._active_axis == "obs_noise_scale" and self._noise is not None:
            return self._noise.transform(observation)
        return np.asarray(observation, dtype=np.float32)

    # ------------------------------------------------------------------
    # Telemetry
    # ------------------------------------------------------------------
    def get_active_disturbance(self) -> dict[str, Any]:
        """Return JSON-safe applied-state telemetry for this simulator."""
        configured = self._active_axis is not None
        active = bool(configured and not self._is_noop)
        status = (
            "inactive"
            if not configured
            else ("noop" if self._is_noop else "applied")
        )
        noise_telemetry = (
            self._noise.to_telemetry() if self._noise is not None else None
        )
        return _json_safe(
            {
                "source": "sim",
                "active": active,
                "configured": configured,
                "applied": configured,
                "noop": bool(self._is_noop),
                "status": status,
                "axis": self._active_axis,
                "severity": float(self._severity),
                "effective_severity": float(self._effective_severity),
                "seed": int(self._seed),
                "revision": int(self._revision),
                "sim_time": float(self.data.time),
                "effective_parameters": self._effective_parameters,
                "pushes_applied": int(self._pushes_applied),
                "push_events": copy.deepcopy(self._push_events),
                "requested_delay_ms": float(
                    self._effective_parameters.get("requested_delay_ms", 0.0)
                    if configured
                    else 0.0
                ),
                "effective_delay_ms": float(
                    self._effective_parameters.get("effective_delay_ms", 0.0)
                    if configured
                    else 0.0
                ),
                "effective_timestep": float(
                    self.effective_timestep
                ),
                "effective_decimation": int(self.effective_decimation),
                "effective_iterations": int(
                    self._effective_iterations
                    if self._active_axis == "solver_dt_scale" and not self._is_noop
                    else self._nominal_iterations
                ),
                "effective_impratio": float(
                    self._effective_impratio
                    if self._active_axis == "solver_dt_scale" and not self._is_noop
                    else self._nominal_impratio
                ),
                "requested_action": (
                    None
                    if self._last_requested_action is None
                    else self._last_requested_action.tolist()
                ),
                "applied_action": (
                    None
                    if self._last_applied_action is None
                    else self._last_applied_action.tolist()
                ),
                "observation_noise": noise_telemetry,
            }
        )

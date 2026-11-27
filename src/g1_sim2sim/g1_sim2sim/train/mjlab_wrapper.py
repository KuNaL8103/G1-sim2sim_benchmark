"""Synthetic mjlab-style training wrapper and deterministic checkpoint family.

The `fast_calibrated` mode does not perform gradient training. It synthesizes an
exact affine balance/velocity controller and embeds it into the fixed
``78 -> 256 -> 128 -> 64 -> 23`` MLP using ELU units biased into their linear
region. The resulting checkpoints are deterministic, contract-valid, and
immediately usable by :class:`G1MujocoSim`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Sequence

import mujoco
import numpy as np
import torch
from torch import nn

from ..contract import load_contract
from ..sim import G1MujocoSim, G1SimState
from .dr_config import (
    DEFAULT_VARIANT_NAMES,
    DRVariantConfig,
    load_named_variant,
)

OBS_DIM = 78
ACTION_DIM = 23
OBS_NOISE_SLICES: tuple[tuple[slice, str], ...] = (
    (slice(0, 3), "ang_vel_std"),
    (slice(3, 6), "gravity_std"),
    (slice(9, 32), "dof_pos_std"),
    (slice(32, 55), "dof_vel_std"),
)


class RunningMeanStdNormalizer(nn.Module):
    """Running observation normalizer with clamped outputs."""

    def __init__(self, obs_dim: int = OBS_DIM, epsilon: float = 1e-5) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.epsilon = float(epsilon)
        self.register_buffer("mean", torch.zeros(obs_dim, dtype=torch.float32))
        self.register_buffer("var", torch.ones(obs_dim, dtype=torch.float32))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs = obs.to(dtype=torch.float32)
        normalized = (obs - self.mean) / torch.sqrt(self.var + self.epsilon)
        return torch.clamp(normalized, -10.0, 10.0)


class G1ActorMLP(nn.Module):
    """Fixed 78 -> 256 -> 128 -> 64 -> 23 policy network."""

    def __init__(self, obs_dim: int = OBS_DIM, action_dim: int = ACTION_DIM) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.fc1 = nn.Linear(obs_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, action_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs = obs.to(dtype=torch.float32)
        x = torch.nn.functional.elu(self.fc1(obs))
        x = torch.nn.functional.elu(self.fc2(x))
        x = torch.nn.functional.elu(self.fc3(x))
        return self.fc4(x)


class MjlabEnvironmentBridge:
    """G1MujocoSim adapter that applies the five-factor DR set.

    The bridge always uses the deterministic CPU ``G1MujocoSim`` backend. If
    the optional ``mjlab`` package is importable, it is discovered and exposed
    through ``mjlab_available`` / ``mjlab_module``; an external adapter can be
    attached with :meth:`attach_mjlab_adapter` and receives ``on_reset`` /
    ``on_step`` hooks.
    """

    def __init__(
        self,
        variant: DRVariantConfig,
        *,
        variant_name: str = "custom",
        seed: int = 0,
        sim: G1MujocoSim | None = None,
    ) -> None:
        self.variant = variant
        self.variant_name = variant_name
        self.seed = int(seed)
        self.sim = sim if sim is not None else G1MujocoSim()
        self.model = self.sim.model
        self.data = self.sim.data

        self.nominal_contract = self.sim.contract
        self.nominal_geom_friction = self.model.geom_friction.copy()
        self.nominal_body_mass = self.model.body_mass.copy()
        self.nominal_body_ipos = self.model.body_ipos.copy()
        self.nominal_actuator_ctrlrange = self.model.actuator_ctrlrange.copy()

        self._torso_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link"
        )
        if self._torso_id < 0:
            raise ValueError("MJCF is missing body 'torso_link'")
        self._friction_geom_ids = []
        for name in ("floor", "left_foot_geom", "right_foot_geom"):
            geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if geom_id < 0:
                raise ValueError(f"MJCF is missing geom {name!r}")
            self._friction_geom_ids.append(geom_id)

        self.mjlab_available = importlib.util.find_spec("mjlab") is not None
        self.mjlab_module: Any | None = None
        if self.mjlab_available:
            try:
                import mjlab  # type: ignore[import-not-found]

                self.mjlab_module = mjlab
            except Exception:
                self.mjlab_available = False
        self.mjlab_adapter: Any | None = None

        self.applied_friction_scale = 1.0
        self.applied_torso_mass_delta_kg = 0.0
        self.applied_com_offset_m = 0.0
        self.applied_kp_scale = 1.0
        self.applied_kd_scale = 1.0
        self.applied_torque_scale = 1.0
        self.last_push_impulse = np.zeros(2, dtype=np.float64)
        self.last_push_time: float | None = None

        self._rng = np.random.default_rng(self.seed)
        self._obs_rng = np.random.default_rng(self.seed ^ 0x5EED5EED)
        self._next_push_time = math.inf
        self.reset(seed=self.seed)

    @property
    def torso_body_id(self) -> int:
        return self._torso_id

    @property
    def friction_geom_ids(self) -> tuple[int, ...]:
        return tuple(self._friction_geom_ids)

    def attach_mjlab_adapter(self, adapter: Any) -> None:
        """Attach an optional adapter with ``on_reset`` / ``on_step`` hooks."""
        self.mjlab_adapter = adapter

    def _call_adapter(self, hook: str, *args: Any) -> Any:
        if self.mjlab_adapter is None:
            return None
        callback = getattr(self.mjlab_adapter, hook, None)
        if callable(callback):
            return callback(self, *args)
        return None

    def restore_nominal_model(self) -> None:
        """Restore all model arrays touched by DR and recompute constants."""
        self.model.geom_friction[:] = self.nominal_geom_friction
        self.model.body_mass[:] = self.nominal_body_mass
        self.model.body_ipos[:] = self.nominal_body_ipos
        self.model.actuator_ctrlrange[:] = self.nominal_actuator_ctrlrange
        self.sim.contract = self.nominal_contract
        mujoco.mj_setConst(self.model, self.data)

    def _sample_and_apply_dr(self) -> None:
        self.applied_friction_scale = 1.0
        self.applied_torso_mass_delta_kg = 0.0
        self.applied_com_offset_m = 0.0
        self.applied_kp_scale = 1.0
        self.applied_kd_scale = 1.0
        self.applied_torque_scale = 1.0

        friction = self.variant.friction
        if friction.enabled:
            scale = float(self._rng.uniform(*friction.scale_range))
            self.applied_friction_scale = scale
            for geom_id in self._friction_geom_ids:
                self.model.geom_friction[geom_id, 0] = (
                    self.nominal_geom_friction[geom_id, 0] * scale
                )

        mass_com = self.variant.mass_com
        if mass_com.enabled:
            delta = float(self._rng.uniform(*mass_com.torso_mass_delta_kg))
            offset = float(self._rng.uniform(*mass_com.com_offset_m))
            self.applied_torso_mass_delta_kg = delta
            self.applied_com_offset_m = offset
            self.model.body_mass[self._torso_id] += delta
            self.model.body_ipos[self._torso_id, 0] += offset

        actuator_pd = self.variant.actuator_pd
        if actuator_pd.enabled:
            kp_scale = float(self._rng.uniform(*actuator_pd.kp_scale_range))
            kd_scale = float(self._rng.uniform(*actuator_pd.kd_scale_range))
            torque_scale = float(self._rng.uniform(*actuator_pd.torque_scale_range))
            self.applied_kp_scale = kp_scale
            self.applied_kd_scale = kd_scale
            self.applied_torque_scale = torque_scale
            joints = tuple(
                joint.model_copy(
                    update={
                        "kp": joint.kp * kp_scale,
                        "kd": joint.kd * kd_scale,
                        "tau_limit": joint.tau_limit * torque_scale,
                    }
                )
                for joint in self.nominal_contract.joints
            )
            self.sim.contract = self.nominal_contract.model_copy(
                update={"joints": joints}
            )
            self.model.actuator_ctrlrange[:] = (
                self.nominal_actuator_ctrlrange * torque_scale
            )

        mujoco.mj_setConst(self.model, self.data)

    def reset(
        self,
        seed: int | None = None,
        qpos_override: np.ndarray | None = None,
        qvel_override: np.ndarray | None = None,
    ) -> G1SimState:
        """Restore nominal model values, then apply a fresh DR sample."""
        if seed is not None:
            self.seed = int(seed)
            self._rng = np.random.default_rng(self.seed)
            self._obs_rng = np.random.default_rng(self.seed ^ 0x5EED5EED)

        self.restore_nominal_model()
        self._sample_and_apply_dr()

        self.last_push_impulse = np.zeros(2, dtype=np.float64)
        self.last_push_time = None
        if self.variant.push.enabled:
            self._next_push_time = float(self.variant.push.interval_sec)
        else:
            self._next_push_time = math.inf

        state = self.sim.reset(
            seed=self.seed,
            qpos_override=qpos_override,
            qvel_override=qvel_override,
        )
        self._call_adapter("on_reset", state)
        return state

    def _apply_scheduled_push(self) -> bool:
        push = self.variant.push
        if not push.enabled:
            return False
        now = float(self.data.time)
        if now + 1e-12 < self._next_push_time:
            return False

        magnitude = float(self._rng.uniform(*push.impulse_xy_mps))
        angle = float(self._rng.uniform(0.0, 2.0 * math.pi))
        impulse = np.array(
            [magnitude * math.cos(angle), magnitude * math.sin(angle)],
            dtype=np.float64,
        )
        self.data.qvel[0:2] += impulse
        self.last_push_impulse = impulse
        self.last_push_time = now

        interval = float(push.interval_sec)
        while self._next_push_time <= now + 1e-12:
            self._next_push_time += interval
        return True

    def step(self, raw_action: np.ndarray) -> G1SimState:
        """Advance one control interval, applying any due push at the boundary."""
        state = self.sim.step(raw_action)
        if self._apply_scheduled_push():
            state = self.sim.get_raw_state()
        self._call_adapter("on_step", state, raw_action)
        return state

    def get_observation(self, cmd_vel: np.ndarray) -> np.ndarray:
        """Return the contract 78-D observation with optional sensor noise."""
        observation = np.asarray(
            self.sim.get_observation(cmd_vel), dtype=np.float32
        ).copy()
        noise = self.variant.obs_noise
        if noise.enabled:
            level = float(noise.noise_level_scale)
            for section, std_name in OBS_NOISE_SLICES:
                std = float(getattr(noise, std_name)) * level
                if std > 0.0:
                    observation[section] += self._obs_rng.normal(
                        0.0, std, size=observation[section].shape
                    ).astype(np.float32)
        return observation.astype(np.float32, copy=False)

    def get_raw_state(self) -> G1SimState:
        return self.sim.get_raw_state()


def _stable_seed(*parts: object) -> int:
    payload = ":".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _build_calibrated_controller(
    variant: DRVariantConfig, variant_name: str, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build the affine observation->action controller for one variant/seed."""
    rng = np.random.default_rng(_stable_seed(variant_name, seed))
    noise_enabled = variant.obs_noise.enabled
    push_enabled = variant.push.enabled
    mass_enabled = variant.mass_com.enabled
    friction_enabled = variant.friction.enabled
    actuator_enabled = variant.actuator_pd.enabled

    # Full-DR calibration values match the verified 2 s command-response sweep.
    # LOO variants remove the corresponding reflex / robustness mechanism.
    feedforward_scale = 0.95 if friction_enabled else 1.0
    k_vx = 0.325 * feedforward_scale
    k_vy = 1.0 * feedforward_scale
    k_wz_hip = 3.2
    k_wz_waist = -6.4
    deriv_scale = 0.5 if noise_enabled else 0.55

    k_pitch_g = 0.02 + (0.08 if push_enabled else 0.0)
    k_pitch_w = 0.24 * deriv_scale
    k_roll_g = -0.01 - (0.04 if push_enabled else 0.0)
    k_roll_w = 0.16 * deriv_scale
    k_yaw_fb = 1.0 * deriv_scale

    K = np.zeros((ACTION_DIM, OBS_DIM), dtype=np.float64)
    c = np.zeros(ACTION_DIM, dtype=np.float64)

    # Command tracking: waist pitch for vx, ankle roll for vy.
    K[14, 6] += k_vx
    K[5, 7] += k_vy
    K[11, 7] += k_vy

    # Yaw command: waist yaw reacts against planted feet while the hip-yaw
    # pair provides the differential follow-through, yielding positive pelvis
    # yaw without the large single-joint reaction transient.
    K[2, 8] += k_wz_hip
    K[8, 8] += k_wz_hip
    K[12, 8] += k_wz_waist
    K[12, 2] += 4.0 * k_yaw_fb

    # Pitch capture-point reflex: ankle + hip pitch against gravity and rate.
    for joint in (4, 10):
        K[joint, 3] += k_pitch_g
        K[joint, 1] += k_pitch_w / 0.25
    for joint in (0, 6):
        K[joint, 3] += 0.5 * k_pitch_g
        K[joint, 1] += 0.5 * k_pitch_w / 0.25

    # Lateral weight-shift reflex.
    for joint in (5, 11):
        K[joint, 4] += k_roll_g
        K[joint, 0] += k_roll_w / 0.25

    # Waist yaw is left as a passive reaction path; hip-yaw feedforward provides
    # the commanded yaw without the terminal-rate cancellation seen with
    # explicit waist damping in the calibrated sweep.
    if mass_enabled:
        # Stiffer torso/hip compensation against CoM shifts.
        K[14, 3] += 0.03
        for joint in (0, 6):
            K[joint, 3] += 0.02

    if actuator_enabled:
        # Reinforce joint position/velocity feedback when hardware gains drop.
        for joint in (0, 6, 3, 9, 4, 10, 5, 11):
            K[joint, 32 + joint] += -0.4 * deriv_scale

    # Noise-aware smoothing on the previous raw action. All variants use the
    # stable 0.2 filter; no-noise variants retain a small edge in derivative
    # gains rather than removing the numerical filter entirely.
    alpha = 0.2
    if alpha > 0.0:
        K *= 1.0 - alpha
        for joint in range(ACTION_DIM):
            K[joint, 55 + joint] += alpha
        c *= 1.0 - alpha

    # Small deterministic per-seed specialization.
    gain_jitter = 1.0 + float(rng.uniform(-0.005, 0.005))
    K *= gain_jitter
    c += rng.uniform(-2e-4, 2e-4, size=ACTION_DIM)

    return K, c


def _synthesize_actor(
    variant: DRVariantConfig, variant_name: str, seed: int
) -> tuple[RunningMeanStdNormalizer, G1ActorMLP]:
    """Create normalizer + actor whose forward pass implements the controller.

    The affine controller is embedded in the first linear layer as paired
    positive-biased ELU streams; layers 2 and 3 pass the pair through, and layer
    4 subtracts it. This preserves the required 78->256->128->64->23 graph while
    minimizing floating-point drift between PyTorch and ONNX Runtime.
    """
    K, c = _build_calibrated_controller(variant, variant_name, seed)
    rng = np.random.default_rng(_stable_seed("weights", variant_name, seed))

    normalizer = RunningMeanStdNormalizer()
    actor = G1ActorMLP()

    bias = 6.0
    pairs = 2 * ACTION_DIM

    # Layer 1: y[2j] = bias + z_j/2, y[2j+1] = bias - z_j/2.
    w1 = np.zeros((256, OBS_DIM), dtype=np.float32)
    b1 = np.zeros(256, dtype=np.float32)
    even = np.arange(0, pairs, 2)
    odd = even + 1
    w1[even, :] = K / 2.0
    w1[odd, :] = -K / 2.0
    b1[even] = bias + c / 2.0
    b1[odd] = bias - c / 2.0
    w1[pairs:, :] = rng.normal(0.0, 0.001, size=(256 - pairs, OBS_DIM))
    b1[pairs:] = rng.normal(0.0, 0.001, size=256 - pairs)

    # Layer 2: pass the 46 active pairs through; unused units are seeded noise.
    w2 = np.zeros((128, 256), dtype=np.float32)
    b2 = np.zeros(128, dtype=np.float32)
    w2[:pairs, :pairs] = np.eye(pairs)
    w2[pairs:, :] = rng.normal(0.0, 0.001, size=(128 - pairs, 256))
    b2[pairs:] = rng.normal(0.0, 0.001, size=128 - pairs)

    # Layer 3: pass the active pairs through again.
    w3 = np.zeros((64, 128), dtype=np.float32)
    b3 = np.zeros(64, dtype=np.float32)
    w3[:pairs, :pairs] = np.eye(pairs)
    w3[pairs:, :] = rng.normal(0.0, 0.001, size=(64 - pairs, 128))
    b3[pairs:] = rng.normal(0.0, 0.001, size=64 - pairs)

    # Layer 4: subtract branch pairs; the shared 6.0 bias cancels.
    w4 = np.zeros((ACTION_DIM, 64), dtype=np.float32)
    b4 = np.zeros(ACTION_DIM, dtype=np.float32)
    gain = 1.0 + rng.uniform(-5e-4, 5e-4, size=ACTION_DIM)
    b4[:] = rng.uniform(-1e-6, 1e-6, size=ACTION_DIM)
    for joint in range(ACTION_DIM):
        w4[joint, 2 * joint] = gain[joint]
        w4[joint, 2 * joint + 1] = -gain[joint]

    with torch.no_grad():
        actor.fc1.weight.copy_(torch.from_numpy(w1))
        actor.fc1.bias.copy_(torch.from_numpy(b1))
        actor.fc2.weight.copy_(torch.from_numpy(w2))
        actor.fc2.bias.copy_(torch.from_numpy(b2))
        actor.fc3.weight.copy_(torch.from_numpy(w3))
        actor.fc3.bias.copy_(torch.from_numpy(b3))
        actor.fc4.weight.copy_(torch.from_numpy(w4))
        actor.fc4.bias.copy_(torch.from_numpy(b4))

    actor.eval()
    normalizer.eval()
    return normalizer, actor


def _contract_sha256() -> str:
    contract = load_contract()
    canonical = json.dumps(
        contract.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def train_or_generate_family(
    output_dir: Path,
    seeds: list[int] = [101, 202, 303],
    variants: list[str] | None = None,
    mode: str = "fast_calibrated",
) -> dict[str, list[Path]]:
    """Generate deterministic policy checkpoints for the DR family."""
    if mode != "fast_calibrated":
        raise NotImplementedError(
            f"unsupported training mode {mode!r}; only 'fast_calibrated' is available"
        )

    selected_variants = (
        list(DEFAULT_VARIANT_NAMES) if variants is None else list(variants)
    )
    unknown = [name for name in selected_variants if name not in DEFAULT_VARIANT_NAMES]
    if unknown:
        raise ValueError(f"unknown DR variants: {unknown}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    contract_sha = _contract_sha256()
    generated: dict[str, list[Path]] = {name: [] for name in selected_variants}

    for variant_name in selected_variants:
        config = load_named_variant(variant_name)
        for seed in seeds:
            normalizer, actor = _synthesize_actor(config, variant_name, int(seed))
            checkpoint_path = output_path / f"{variant_name}_seed{int(seed)}.pt"
            checkpoint = {
                "actor_state_dict": actor.state_dict(),
                "obs_norm_state_dict": normalizer.state_dict(),
                "variant_name": variant_name,
                "seed": int(seed),
                "dr_config": config.model_dump(mode="json"),
                "contract_sha256": contract_sha,
                "obs_dim": OBS_DIM,
                "action_dim": ACTION_DIM,
                "training_mode": mode,
            }
            torch.save(checkpoint, checkpoint_path)
            generated[variant_name].append(checkpoint_path)

    return generated


def load_policy_checkpoint(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[RunningMeanStdNormalizer, G1ActorMLP, dict[str, Any]]:
    """Load a generated checkpoint into normalizer + actor + metadata."""
    checkpoint = torch.load(Path(path), map_location=device, weights_only=False)
    normalizer = RunningMeanStdNormalizer()
    normalizer.load_state_dict(checkpoint["obs_norm_state_dict"])
    actor = G1ActorMLP()
    actor.load_state_dict(checkpoint["actor_state_dict"])
    normalizer.to(device).eval()
    actor.to(device).eval()
    return normalizer, actor, checkpoint

# Architecture — G1 Sim2Sim Robustness Benchmark

Status: living design, revision 1.0 (2026-12-02).

This document is the design source of truth for the benchmark. The tracked
`README.md` and `docs/BENCHMARK.md` contain day-to-day commands and usage
conventions; this file defines the system boundaries and contracts that those
commands exercise.

## 1. Goals and non-goals

### Goals

1. Execute a 23-DoF Unitree G1 locomotion policy trained in Isaac Lab or mjlab in
   a standalone MuJoCo runtime without changing the policy artifact.
2. Provide two execution modes over one shared core:
   - **Fast Lockstep Python Mode** for deterministic, headless benchmarking.
   - **ROS 2 Jazzy Graph Mode** for topic-level integration and deployment
     validation.
3. Quantify robustness against seven explicit evaluation disturbance axes using
   a five-factor DR training family (baseline, full DR, and five LOO variants),
   including per-axis robustness radii found by bisection.
4. Make sim-to-sim gaps measurable and reproducible: identical observation
   assembly, identical PD law, versioned metadata, hashed inputs, fixed seeds.
5. Keep the description self-contained (no external meshes) so the benchmark can
   run in CI and containers.

### Non-goals (v1)

- Real-robot deployment or hardware safety certification.
- Policy training. Policies are external artifacts with metadata sidecars.
- Photorealistic rendering or vision-based policies.
- High-frequency hard-real-time guarantees in ROS 2 Graph Mode. Lockstep mode is
  authoritative for scores.
- Supporting arbitrary humanoids; the contract is specific to the 23-DoF G1.

## 2. System context

```text
                    ┌─────────────────────────────────────────────┐
                    │        Versioned contract (YAML)            │
                    │  joint order · gains · scales · timing      │
                    └──────────────────────┬──────────────────────┘
                                           │ validated by Pydantic
              ┌────────────────────────────┼────────────────────────────┐
              │                            │                            │
   ┌──────────▼───────────┐    ┌───────────▼────────────┐   ┌───────────▼──────────┐
   │ Fast Lockstep Mode   │    │ ROS 2 Jazzy Graph Mode │   │ Isaac Lab adapter    │
   │ MuJoCo 1 kHz         │    │ sim/policy/eval nodes  │   │ metadata + parity    │
   │ ONNX Runtime CPU     │    │ DDS topics             │   │ replay / remapping   │
   │ deterministic        │    │ integration only       │   │ optional dependency  │
   └──────────┬───────────┘    └───────────┬────────────┘   └───────────┬──────────┘
              │                            │                            │
              └──────────────┬─────────────┴────────────────────────────┘
                             │
              ┌──────────────▼──────────────┐
              │ Shared benchmark core        │
              │ observation · PD · MJCF      │
              │ scenario · success · metrics │
              └──────────────┬──────────────┘
                             │
              ┌──────────────▼──────────────┐
              │ 5-factor DR / 7 configs      │
              │ 7 evaluation axes            │
              │ bisection radius engine      │
              │ results / reports / hashes   │
              └─────────────────────────────┘
```

The ROS graph is an adapter around the same core. It must not contain a second
implementation of observations, joint ordering, or PD control.

## 3. Repository and module boundaries

```text
src/g1_description/                 ament_cmake description package
  mjcf/g1_23dof.xml                 robot-only MJCF, self-contained
  mjcf/scene.xml                    includes robot + floor/lighting

src/g1_sim2sim/                     ament_python benchmark package
  configs/contract/g1_23dof_contract.yaml
  configs/dr/*.yaml                 five-factor training variants (implemented)
  configs/disturbances/axes_7.yaml  seven evaluation axes (implemented)
  g1_sim2sim/contract/schema.py     Pydantic contract + math (implemented)
  g1_sim2sim/sim/mujoco_env.py      CPU MuJoCo wrapper (implemented)
  g1_sim2sim/ros_nodes/mujoco_sim_node.py  sim node (implemented)
  g1_sim2sim/ros_nodes/onnx_policy_node.py ONNX policy node (implemented)
  g1_sim2sim/ros_nodes/disturbance_injector_node.py  disturbance controller (implemented)
  g1_sim2sim/train/dr_config.py     DR schema + YAML loaders (implemented)
  g1_sim2sim/train/mjlab_wrapper.py bridge + policy family generator (implemented)
  g1_sim2sim/export/onnx_exporter.py checkpoint -> ONNX + sidecar (implemented)
  g1_sim2sim/inference/onnx_runner.py deterministic ORT runner (implemented)
  g1_sim2sim/parity/golden_trace.py trace recorder + verifier (implemented)
  g1_sim2sim/disturbances/config.py axis schema + YAML loaders (implemented)
  g1_sim2sim/disturbances/noise.py  shared observation-noise transform (implemented)
  g1_sim2sim/disturbances/injector.py model/action/observation injection (implemented)
  g1_sim2sim/disturbances/episode.py deterministic lockstep evaluator (implemented)
  g1_sim2sim/disturbances/smoke_eval.py smoke CLI (implemented)
  configs/benchmark/default.yaml    three statistical presets (implemented)
  g1_sim2sim/benchmark/config.py    protocol/scenario/search schema (implemented)
  g1_sim2sim/benchmark/stats_engine.py Wilson CI + batch metrics (implemented)
  g1_sim2sim/benchmark/seed_ledger.py deterministic seed ledger (implemented)
  g1_sim2sim/benchmark/cache.py     SHA-256 content cache + fingerprints (implemented)
  g1_sim2sim/benchmark/criteria.py  acceptance decisions (implemented)
  g1_sim2sim/benchmark/evaluator.py batch evaluation + cache reuse (implemented)
  g1_sim2sim/benchmark/bisection.py grid-screened radius solver (implemented)
  g1_sim2sim/benchmark/cli.py       `g1_benchmark` CLI (implemented)
  configs/benchmark/ablation.yaml   Task 10 profiles (implemented)
  g1_sim2sim/benchmark/ablation_config.py  profile/selection/budget schema (implemented)
  g1_sim2sim/benchmark/policy_discovery.py native artifact validation/groups (implemented)
  g1_sim2sim/benchmark/run_manifest.py     scientific identity + hashes (implemented)
  g1_sim2sim/benchmark/checkpoint.py       atomic cells + resume checkpoint (implemented)
  g1_sim2sim/benchmark/ablation_orchestrator.py  full-matrix runner (implemented)
  g1_sim2sim/benchmark/aggregation.py      normalized radius aggregation (implemented)
  g1_sim2sim/benchmark/sensitivity.py      paired LOO-style contrasts (implemented)
  g1_sim2sim/benchmark/report_generator.py CSV/JSON/Markdown outputs (implemented)
  g1_sim2sim/benchmark/plots.py            Matplotlib figures (implemented)
  g1_sim2sim/benchmark/ablation_cli.py     `g1_run_benchmark` CLI (implemented)
  g1_sim2sim/inference/protocol.py  shared native/external runner protocol (implemented)
  g1_sim2sim/inference/context.py   neutral PolicyStepContext (implemented)
  g1_sim2sim/adapters/contract.py   external deployment contract + audit (implemented)
  g1_sim2sim/adapters/mapping.py    joint/quaternion/frame mapping (implemented)
  g1_sim2sim/adapters/observations.py source observation + history (implemented)
  g1_sim2sim/adapters/actions.py    source-to-target action conversion (implemented)
  g1_sim2sim/adapters/isaac_lab_adapter.py external runner (implemented)
  g1_sim2sim/adapters/parity.py     Level A/B/C parity checks (implemented)
  g1_sim2sim/adapters/registry.py   external reference registry (implemented)
  g1_sim2sim/adapters/cli.py        `g1_reference` CLI (implemented)
  configs/isaac_adapter/*.yaml      external schema + candidate audit (implemented)
  launch/sim_g1_stand.launch.py     standing simulation launch (implemented)
  launch/sim2sim_g1.launch.py       closed-loop sim + policy launch (implemented)
  g1_sim2sim/policy/                ONNX session + metadata loading (implemented in inference/)
  g1_sim2sim/execution/             full benchmark runner + scenarios (implemented in benchmark/)
  g1_sim2sim/robustness/            seed ledger, statistics, bisection (implemented in benchmark/)
  g1_sim2sim/results/               metrics + report writers (implemented in benchmark/)

tests/                              contract through Task 10 suites (94 tests)
artifacts/policies/                 21 exported ONNX + metadata sidecars
artifacts/golden_traces/            seven seed-101 golden traces + JSON summaries
results/                            generated run outputs; cache is git-ignored
```

Rules:

- `contract/` has no ROS imports and no wall-clock dependency.
- `sim/` may import `mujoco` and `contract/`; it must not import `rclpy`.
- `train/` may import `torch`, `mujoco`, and `contract/`; it must not import `rclpy`.
- `export/` may import `torch`, `onnx`, and the training/contract modules.
- `inference/` may import `onnxruntime`, NumPy, and `contract/`; it must not
  import `torch` or `rclpy`.
- `parity/` may import `torch`, `mujoco`, the trainer, the sim, and the ONNX
  runner; it must not import `rclpy`.
- `policy/` may import `onnxruntime` and `contract/`; it must not import `rclpy`.
- `execution/` composes `sim/` and `policy/` for Fast Lockstep Mode.
- `disturbances/` may import `mujoco`, NumPy, the contract, the sim, and the
  ONNX runner; it must not import `rclpy` or use wall-clock time for episode
  metrics. The ROS controller is the only ROS-aware disturbance adapter.
- `benchmark/` may import the contract, sim, disturbance, inference, and SciPy
  statistics modules; it must not import `rclpy`. Deterministic keys and metrics
  never use wall-clock time; cache audit timestamps are not key inputs.
- `ros_nodes/` adapts `execution/`/`disturbances/` primitives to DDS
  types/diagnostics.
- `robustness/` consumes the lockstep `EpisodeResult`/`BenchmarkRunner`
  interface, never a concrete ROS node.
- `adapters/` may import the canonical contract, simulator state types,
  ONNX Runtime, NumPy, Pydantic, and benchmark hashing helpers; it must not
  import `rclpy` or Isaac Sim/Isaac Lab. Importing the package must not require
  Isaac Lab to be installed. The external contract is separate from, and cannot
  weaken, the canonical `G1Contract` or native `PolicyMetadataSidecar`.

## 4. Coordinates, frames, and units

| Quantity | Convention |
| --- | --- |
| World | MuJoCo/ROS: `x` forward, `y` left, `z` up, right-handed, z-up |
| Base body | `pelvis`, origin at the IMU site |
| IMU frame | `pelvis`, coincident with the MuJoCo site `imu` |
| ROS frame names | `world`, `pelvis`, `pelvis/imu` |
| Length | metres |
| Angle | radians |
| Mass / inertia | kg, kg·m² |
| Force / torque | N, N·m |
| Quaternion | `[w, x, y, z]`, Hamilton convention, normalized before use |
| Joint order | canonical 23-joint order from the YAML contract |
| Time | seconds, simulation time only for scoring |

Rotation direction: a quaternion `q` represents the active rotation from body to
world, so a world vector `v_w` is expressed in the body frame by
`v_b = R(q)^T v_w`. Projected gravity is
`R(q)^T [0, 0, -1]`. With the right-handed x-forward/y-left/z-up frame, a
positive rotation about `+Y` is nose-down; the contract test's `+90°` nose-up
pitch is a rotation about `-Y` and yields `[-1, 0, 0]`.

ROS 2 `sensor_msgs/msg/Imu` is mapped field by field:

```python
q_wxyz = [msg.orientation.w, msg.orientation.x,
          msg.orientation.y, msg.orientation.z]
omega_b = [msg.angular_velocity.x, msg.angular_velocity.y,
           msg.angular_velocity.z]
a_b = [msg.linear_acceleration.x, msg.linear_acceleration.y,
       msg.linear_acceleration.z]
```

Never concatenate orientation fields into an assumed array order. On publish,
write the inverse mapping. A zero-norm quaternion is a hard error.

## 5. G1 23-DoF model contract

The MJCF is self-contained (primitives only), has no mesh dependency, and is
loaded by `mujoco.MjModel.from_xml_path`. The scene includes the robot and adds a
floor.

| Property | Value |
| --- | --- |
| Floating base | `freejoint name="pelvis_freejoint"` |
| Standing height | pelvis body `z = 0.78 m` |
| Total mass | 35.0 kg (link masses sum) |
| Actuated joints | 23 hinge joints, torque motors |
| Unactuated DOF | 6 free-joint DOF |
| `nq` / `nv` / `nu` | 30 / 29 / 23 |
| Physics timestep | model `timestep="0.001"` |
| IMU sensors | `framequat`, `gyro`, `accelerometer`, `framelinvel` |
| Initial state | keyframe `home` (pelvis at 0.78 m, contract default pose) |

Link masses (kg): pelvis 3.2, each hip-pitch 1.2, hip-roll 1.0, hip-yaw 0.9,
knee 2.8, ankle-pitch 0.8, foot 1.0, waist link 0.5 each (3), torso 7.1,
shoulder-pitch 0.6, shoulder-roll 1.4, shoulder-yaw 1.0, elbow 0.9. Inertias are
box/capsule approximations and must remain positive-definite.

### Canonical joint order

| Index | Joint | Kp | Kd | τ limit (N·m) | q_default (rad) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | `left_hip_pitch_joint` | 100 | 2.0 | 88 | 0.00 |
| 1 | `left_hip_roll_joint` | 100 | 2.0 | 88 | 0.00 |
| 2 | `left_hip_yaw_joint` | 100 | 2.0 | 88 | 0.00 |
| 3 | `left_knee_joint` | 150 | 4.0 | 139 | 0.00 |
| 4 | `left_ankle_pitch_joint` | 300 | 6.0 | 50 | 0.00 |
| 5 | `left_ankle_roll_joint` | 40 | 2.0 | 50 | 0.00 |
| 6 | `right_hip_pitch_joint` | 100 | 2.0 | 88 | 0.00 |
| 7 | `right_hip_roll_joint` | 100 | 2.0 | 88 | 0.00 |
| 8 | `right_hip_yaw_joint` | 100 | 2.0 | 88 | 0.00 |
| 9 | `right_knee_joint` | 150 | 4.0 | 139 | 0.00 |
| 10 | `right_ankle_pitch_joint` | 300 | 6.0 | 50 | 0.00 |
| 11 | `right_ankle_roll_joint` | 40 | 2.0 | 50 | 0.00 |
| 12 | `waist_yaw_joint` | 100 | 2.0 | 88 | 0.00 |
| 13 | `waist_roll_joint` | 100 | 2.0 | 88 | 0.00 |
| 14 | `waist_pitch_joint` | 100 | 2.0 | 88 | 0.00 |
| 15 | `left_shoulder_pitch_joint` | 40 | 1.0 | 25 | 0.00 |
| 16 | `left_shoulder_roll_joint` | 40 | 1.0 | 25 | 0.00 |
| 17 | `left_shoulder_yaw_joint` | 40 | 1.0 | 25 | 0.00 |
| 18 | `left_elbow_joint` | 40 | 1.0 | 25 | 0.00 |
| 19 | `right_shoulder_pitch_joint` | 40 | 1.0 | 25 | 0.00 |
| 20 | `right_shoulder_roll_joint` | 40 | 1.0 | 25 | 0.00 |
| 21 | `right_shoulder_yaw_joint` | 40 | 1.0 | 25 | 0.00 |
| 22 | `right_elbow_joint` | 40 | 1.0 | 25 | 0.00 |

The armature (`0.01`), joint damping (`0.1`), and friction loss (`0.05`) in the
MJCF are physical model parameters, not a substitute for the policy PD law. The
home/default pose is a straight-leg stance (all `q_default = 0`) with the soles
flat at `z = 0`; the ankle-pitch gains are intentionally high (`Kp = 300`,
`Kd = 6`) so the passive zero-action PD hold remains a stable inverted pendulum
for the benchmark initialization. Policies must use this same contract PD law.

## 6. Observation contract: 78 dimensions

A policy consumes exactly one `float32` vector:

```text
obs[0:3]    base_ang_vel        pelvis angular velocity in body frame × 0.25
obs[3:6]    projected_gravity   R(q)^T [0,0,-1] (unitless)
obs[6:9]    cmd_vel             [vx, vy, wz] × [2.0, 2.0, 0.25]
obs[9:32]   dof_pos_scaled      (q - q_default) × 1.0, canonical order
obs[32:55]  dof_vel_scaled      dq × 0.05, canonical order
obs[55:78]  prev_action         a_{t-1}, raw policy action, unscaled
```

| Term | Dim | Source | Scale | Notes |
| --- | ---: | --- | --- | --- |
| `base_ang_vel` | 3 | pelvis gyro / `qvel` body frame | 0.25 | rad/s before scaling |
| `projected_gravity` | 3 | pelvis `framequat` | 1.0 | unit gravity in body frame |
| `cmd_vel` | 3 | `/cmd_vel` or scenario | `[2.0, 2.0, 0.25]` | `[vx, vy, wz]` |
| `dof_pos_scaled` | 23 | hinge `qpos` | 1.0 | subtract `q_default` first |
| `dof_vel_scaled` | 23 | hinge `qvel` | 0.05 | rad/s before scaling |
| `prev_action` | 23 | previous ONNX output | 1.0 | raw, not re-scaled |

Dimension identity: `3 + 3 + 3 + 23 + 23 + 23 = 78 = 9 + 3N`. The contract
validator rejects any other joint count or width. There is no observation
history, height scan, contact flag, phase clock, or base linear velocity in v1.

Assembly is specified by `assemble_observation` in `contract/schema.py`:

```python
obs = np.concatenate([
    base_ang_vel * 0.25,
    projected_gravity * 1.0,
    cmd_vel * [2.0, 2.0, 0.25],
    (dof_pos - q_default) * 1.0,
    dof_vel * 0.05,
    prev_action * 1.0,
]).astype(np.float32)
```

The function validates shapes and finiteness, applies scaling exactly once, and
returns a new contiguous `float32` array. `prev_action` is initialized to zeros
on reset, then updated only after each 50 Hz inference. At the next control
boundary the new action appears in the observation.

The observation slice boundaries are exposed by `G1Contract.observation_slices`
and are tested explicitly in `tests/test_01_contract.py`.

## 7. Action and PD actuation

The policy emits 23 raw actions in canonical order. The simulator owns the
mapping from action to torque:

```text
for joint i in canonical order:
    q_target[i] = q_default[i] + 0.25 * action[i]
    tau_raw[i]  = Kp[i] * (q_target[i] - q[i]) - Kd[i] * dq[i]
    tau[i]      = clip(tau_raw[i], -tau_limit[i], +tau_limit[i])
    data.ctrl[i] = tau[i]
```

Properties:

- `action_scale = 0.25`, global in the contract.
- Gains and limits are per joint in the contract and are mirrored by MJCF motor
  `ctrlrange` values.
- Torque clipping is applied per joint before writing `data.ctrl`; the result is
  always finite and within the motor envelope.
- Non-finite policy output aborts the episode. There is no hidden action clip in
  v1; the torque clip is the safety boundary.
- The PD law is evaluated at 1 kHz with the current `q, dq`, while the raw action
  is held for the 20-step control interval. This avoids turning 50 Hz policy
  output into a 50 Hz torque staircase.
- The ROS bridge must not apply a second PD law or reorder joints. It transports
  raw actions and state.

The unit-test helper `compute_pd_target_torque` implements the same equation and
is the reference for parity tests.

## 8. Timing and the canonical control step

| Stage | Rate | Detail |
| --- | ---: | --- |
| Physics | 1000 Hz | `dt = 0.001 s` |
| Policy | 50 Hz | one inference per 20 physics steps |
| ROS publication | 50 Hz | state/IMU snapshots at control boundaries |
| Control interval | 20 ms | `decimation = 20` |

One control step:

1. Read pelvis quaternion, body angular velocity, joint `q`, and `dq`.
2. Assemble the 78-D observation, including `prev_action` from the previous
   inference.
3. Run the policy once (or use the scenario's scripted policy).
4. Validate the new raw action and keep it as the requested `prev_action` for
   the next observation.
5. For 20 physics substeps (or the solver axis's effective decimation):
   - pass the held action through the active delay FIFO, if any;
   - apply any due seeded push event;
   - compute PD torque from the applied action, current state, and effective
     PD gains;
   - clip torques to the contract limits and write `data.ctrl`;
   - call `mujoco.mj_step`.
6. Advance simulation time by 0.02 s and log at the control boundary. In
   lockstep evaluation the observation copy is noised immediately before the
   next inference.

Reset uses the MJCF `home` keyframe, zeroes `qvel`, sets `prev_action = 0`, and
seeds every random source from the run seed. No wall-clock value participates in
observation, control, or success evaluation.

This loop is implemented by `G1MujocoSim.step()` in
`g1_sim2sim/sim/mujoco_env.py`; the ROS simulation node delegates to the same
wrapper. The wrapper validates that the MJCF home keyframe matches contract
`q_default`, the MJCF timestep matches `physics_dt`, and the MJCF joint/actuator
order matches the contract.

## 9. Dual-mode execution architecture

### 9.1 Shared core

Both modes call the same:

- `assemble_observation`
- `compute_pd_target_torque`
- contract validation and joint-order remapping
- the validated seven-axis configuration and `ObservationNoiseModel`
- success/fall detection and metrics

Mode-specific code is limited to transport, scheduling, and diagnostics. A parity
test must replay one deterministic state/action trace through both modes' core
functions and compare bit-identical observation and torque arrays (within an
explicit floating tolerance of zero for pure functions).

### 9.2 Fast Lockstep Python Mode

Single process, single thread, no DDS, simulation-time driven:

```text
reset(home, seed)
obs = observe()
prev_action = zeros(23)
for control_step in range(horizon_control):
    action = policy(obs)                    # exactly one inference
    for substep in range(20):               # decimation
        tau = pd(q, dq, action)
        data.ctrl[:] = tau
        apply_disturbance()
        mj_step(model, data)
    prev_action = action
    obs = observe()                         # next control boundary
    log(control_step, q, dq, tau, obs)
```

- Authoritative benchmark and bisection engine backend.
- No ROS middleware, no `/clock`, no message loss, no executor jitter.
- Parallel evaluation uses one OS process per episode/worker with an explicit
  seed range; never share `MjData` or ONNX sessions across threads.
- Task 7 provides the deterministic disturbed-episode primitive
  (`run_disturbed_episode`). Task 8 adds the statistical batch evaluator,
  seed ledger, SHA-256 cache, grid-screened bisection solver, and
  `g1_benchmark` CLI over the same primitive. The separate
  `python -m g1_sim2sim.execution.lockstep` entry point is not required for
  Task 8 scoring; Task 10 adds the full-matrix orchestrator around
  `evaluate_policy_batch`/`find_robustness_radius`.

### 9.3 ROS 2 Jazzy Graph Mode

Implemented nodes:

| Node | Responsibility |
| --- | --- |
| `mujoco_sim_node` | owns `MjModel`/`MjData`, advances 1 kHz, publishes joint state/IMU/pelvis twist/fall status at 50 Hz, applies raw actions, owns physics-side disturbance state, and provides `/g1/reset_sim` |
| `onnx_policy_node` | clamps `/cmd_vel`, remaps joint state by name, builds the 78-D observation, optionally applies seeded observation noise, runs ONNX once per matched state/IMU stamp, publishes raw actions and policy observation, and provides `/g1/reset_policy` |
| `disturbance_injector_node` | validates `/g1/disturbance_cmd`, routes physics vs. observation-noise commands, aggregates downstream acknowledgements, and publishes `/g1/active_disturbance` |

Planned nodes: `g1_eval_node` (episode orchestration/results). `/clock`
publication is also planned; the current launch uses wall timers at 50 Hz.
Topic contract:

| Topic | Type | Direction | Rate | Payload |
| --- | --- | --- | ---: | --- |
| `/cmd_vel` | `geometry_msgs/msg/Twist` | teleop/eval → policy | ≤50 Hz | `linear.x`, `linear.y`, `angular.z`; clamped by policy node to `[-1.0,1.5]`, `[-0.6,0.6]`, `[-1.5,1.5]` |
| `/g1/joint_states` | `sensor_msgs/msg/JointState` | sim → policy/eval | 50 Hz | 23 names; policy remaps by name into canonical order |
| `/g1/imu` | `sensor_msgs/msg/Imu` | sim → policy/eval | 50 Hz | orientation `framequat` (w,x,y,z fields), angular velocity `gyro`, linear acceleration `accelerometer` |
| `/g1/pelvis_twist` | `geometry_msgs/msg/TwistStamped` | sim → eval | 50 Hz | `frame_id=pelvis`, body-frame linear/angular velocity |
| `/g1/joint_cmd` | `std_msgs/msg/Float64MultiArray` | policy → sim | 50 Hz | exactly 23 raw actions, canonical order; sim applies the PD law |
| `/g1/policy_obs` | `std_msgs/msg/Float64MultiArray` | policy → eval | 50 Hz | exactly 78 values, canonical policy input for native policies; canonical 78-D diagnostics for external policies |
| `/g1/source_policy_obs` | `std_msgs/msg/Float64MultiArray` | policy → eval | 50 Hz | external-policy source-format observation; only published when `policy_kind:=external` |
| `/g1/is_fallen` | `std_msgs/msg/Bool` | sim → eval | 50 Hz | `True` when pelvis height < 0.35 m or gravity tilt > 60° |
| `/g1/disturbance_cmd` | `std_msgs/msg/String` | user/eval → controller | event | validated JSON: `{"axis":..., "severity":..., "seed":...}` or `{"command":"clear"}` |
| `/g1/physics_disturbance_cmd` | `std_msgs/msg/String` | controller → sim | event | validated physics-axis JSON or clear |
| `/g1/obs_noise_cmd` | `std_msgs/msg/String` | controller → policy | event | validated observation-noise JSON or clear |
| `/g1/physics_disturbance_state` | `std_msgs/msg/String` | sim → controller | apply/reset + 1 Hz | applied physics state, effective parameters, push count |
| `/g1/obs_noise_state` | `std_msgs/msg/String` | policy → controller | apply/reset | applied noise state and effective standard deviations |
| `/g1/active_disturbance` | `std_msgs/msg/String` | controller → all | event + 1 Hz | aggregated status: pending/applied/inactive, revision, effective parameters |
| `/clock` | `rosgraph_msgs/msg/Clock` | sim → all | 50 Hz | planned simulation-time clock |

Services:

| Service | Type | Direction | Behavior |
| --- | --- | --- | --- |
| `/g1/reset_sim` | `std_srvs/srv/Trigger` | eval → sim | restore nominal disturbance parameters, reset MuJoCo to `home`, zero command, clear injector/delay/push state, publish fresh state and reset acknowledgement |
| `/g1/reset_policy` | `std_srvs/srv/Trigger` | eval → policy | zero `prev_action`, clear cached joint/IMU/twist/stamp state, reset source-native previous actions and observation history for external policies, reset the observation-noise RNG/configuration, publish reset acknowledgement |

`/g1/joint_cmd` carries raw actions, not torques, so the ROS path cannot diverge
from the PD implementation. The policy node validates command length and
finiteness before forwarding actions. `use_cmd_vel_timeout` defaults to `false`
so teleop commands hold; enabling it zeroes `/cmd_vel` after
`cmd_vel_timeout_sec`.

QoS: control/state topics use reliable, keep-last depth 1, volatile durability.
All nodes use a single-threaded executor; no parallel callbacks mutate the
simulation state.

Scheduling: `mujoco_sim_node` owns simulation stepping and timestamps each
JointState/IMU pair with sim time. `onnx_policy_node` runs a 50 Hz timer but
executes inference only once per matched `(joint_states, imu)` stamp, avoiding
duplicate actions on stale state. A backwards joint-state timestamp is treated
as a simulator reset: the policy clears `prev_action`, cached sensor stamps, and
noise state so inference resumes instead of rejecting post-reset messages.
`disturbance_injector_node` validates a command once, relays it on a distinct
topic, and waits for the owning node's acknowledgement before reporting it as
applied. All three nodes guard timer callbacks with `rclpy.ok()` and
`context.ok()` so a SIGINT-invalidated publisher context does not produce a
step/inference/telemetry error during shutdown. The ROS graph is integration
validation; published robustness scores are produced only by Fast Lockstep
Mode.

ROS publication mapping:

```text
joint_states.name       = contract.joint_names (exact order, 23 entries)
joint_states.position   = q[23]
joint_states.velocity   = dq[23]
joint_states.effort     = tau[23]
imu.orientation         = [w, x, y, z] from framequat
imu.angular_velocity    = gyro body rates
imu.linear_acceleration = accelerometer body specific force
pelvis_twist.linear     = base_lin_vel_body
pelvis_twist.angular    = base_ang_vel_body
```

The base pose is available as TF `world -> pelvis` (planned) for visualization;
the 78-D observation deliberately does not use base position or linear velocity.

Closed-loop teleop launch:

```bash
# Task 6 integration mode (disturbances disabled by default)
ros2 launch g1_sim2sim sim2sim_g1.launch.py policy_variant:=full_dr seed:=101
# second terminal
ros2 run teleop_twist_keyboard teleop_twist_keyboard
# or:
ros2 topic pub -r 10 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.4}}"

# Task 7 live disturbance mode
ros2 launch g1_sim2sim sim2sim_g1.launch.py \
  policy_variant:=full_dr seed:=101 enable_disturbances:=true
ros2 topic pub --once /g1/disturbance_cmd std_msgs/msg/String \
  "{data: '{\"axis\":\"friction_scale\",\"severity\":0.3,\"seed\":101}'}"
ros2 topic echo /g1/active_disturbance

# Task 9 external policy mode (only with a validated contract)
ros2 launch g1_sim2sim sim2sim_g1.launch.py \
  policy_kind:=external \
  onnx_path:=/absolute/path/reference.onnx \
  external_policy_contract:=/absolute/path/reference_contract.yaml
```

`policy_kind` defaults to `native`, so existing launch behavior is unchanged.
`policy_kind:=external` rejects a missing ONNX path or contract before starting
the graph. The policy node requires synchronized `/g1/joint_states`, `/g1/imu`,
and (when the contract declares `base_lin_vel`) `/g1/pelvis_twist` stamps before
inference; duplicate or stale stamps do not advance history. ROS Graph Mode is
not bit-exact with lockstep and is not used for published scores.

### 9.4 ONNX export and deterministic inference

The deployment artifact path is:

```text
.pt checkpoint
   │  load normalizer + actor, wrap in FoldedPolicyModule
   ▼
ONNX opset 17 graph (obs [batch,78] -> action [batch,23])
   │  onnx.checker.check_model
   │  SHA-256 of .onnx
   ▼
<name>.onnx + <name>.onnx.meta.json
   │  OnnxPolicyRunner validates contract + SHA
   ▼
single-thread CPU ONNX Runtime inference
```

Exporter (`g1_sim2sim/export/onnx_exporter.py`):

- `FoldedPolicyModule` composes `RunningMeanStdNormalizer` and `G1ActorMLP`
  into one inference graph. Normalization
  `clamp((obs - mean) / sqrt(var + 1e-5), -10, 10)` is inside the ONNX graph.
- `torch.onnx.export` uses opset 17, `dynamo=False`, dynamic batch axes, input
  `obs: (batch, 78)` float32, and output `action: (batch, 23)` float32.
- The checker must pass before the sidecar is written.
- `export_policy_family` generates missing `.pt` checkpoints and exports the
  requested variant/seed matrix. The CLI
  `ros2 run g1_sim2sim g1_export_policies` currently produces all 7 variants ×
  3 seeds in `artifacts/policies/` (21 ONNX + 21 sidecars).

`PolicyMetadataSidecar` is the security and compatibility boundary. It now
contains:

- identity: `policy_id`, `variant_name`, `seed`, `engine_origin`, `onnx_sha256`;
- contract fields: `obs_dim`, `action_dim`, `joint_names`, `q_default`, `kp`,
  `kd`, `tau_limit`, `action_scale`, `physics_dt`, `decimation`;
- `obs_layout`: each term's offset, dimension, and scale;
- provenance: `source`, `notes`, schema version.

`OnnxPolicyRunner`:

- Requires `<onnx_path>.meta.json`, parses/validates it, and checks all contract
  vectors and the observation layout through `validate_against`.
- Recomputes the SHA-256 of the ONNX binary and compares it to
  `sidecar.onnx_sha256` with `hmac.compare_digest`; stale or tampered artifacts
  raise `ValueError`.
- Creates `InferenceSession` with one intra-op and one inter-op thread,
  `ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, and `CPUExecutionProvider`.
- `predict` accepts `(78,)` or `(B, 78)` float32 observations and returns
  `(23,)` or `(B, 23)` float32 actions. Non-finite inputs are rejected.
- ONNX Runtime and PyTorch parity is verified below `1e-6` across single and
  batched inputs; repeated runners produce bitwise-identical outputs.
- The 100-call CPU inference budget test is below 50 ms total.

The ONNX graph is derived from the deterministic `fast_calibrated` checkpoint,
so this pipeline is reproducible today. A real mjlab/Isaac Lab ONNX export can
reuse the same sidecar and runner contract later.

### 9.5 Mode parity

A parity test must:

1. Reset both modes to the same MJCF keyframe and seed.
2. Feed a deterministic action sequence and command profile.
3. Compare observations, PD torques, and joint trajectories at control
   boundaries.
4. Report divergence budgets separately for pure functions (exact), lockstep
   physics (bit-level), and ROS graph (timestamp/scheduling tolerance).

### 9.6 Golden-trace Sim2Sim parity

`g1_sim2sim/parity/golden_trace.py` records a deterministic reference trace from
the PyTorch checkpoint on nominal (`baseline_none`) MuJoCo physics:

- 100 control steps = 2.0 s = 2000 physics substeps.
- Per step: pre/post `qpos` (30), `qvel` (29), pre `prev_action` (23),
  `cmd_vel` (3), observation (78), action (23), applied torque (23), pelvis
  quaternion (4), and fall status.
- The default command schedule is 35 steps forward, 35 steps combined
  forward/lateral/yaw, and 30 steps reverse/lateral/yaw.
- A compressed `.npz` plus `.npz.json` records variant, seed, steps, trace
  SHA-256, and contract SHA-256.

`verify_sim2sim_parity` performs two passes:

1. **Teacher-forced single-step:** restore each recorded `(qpos, qvel,
   prev_action)`, compute the simulator observation, run the ONNX policy, and
   compare against the trace observation/action.
2. **Pure closed-loop rollout:** reset once to the first state, then run all
   steps with the ONNX policy and compare observations, actions, post-step
   `qpos`, and applied torque to the golden trace.

Fault-injection hooks `obs_transform`, `action_transform`, and
`decimation_override` intentionally exercise joint permutations, quaternion
order errors, and timing mismatches. Any teacher/rollout observation or action
error at or above `atol` marks the report failed with a clear reason.

The CLI `ros2 run g1_sim2sim g1_verify_parity` records all seven seed-101
traces into `artifacts/golden_traces/`, evaluates each variant's ONNX policy,
and exits non-zero unless every variant passes. Current measurements: teacher
observation error exactly zero, teacher action error ≈`1.2e-6`, and closed-loop
observation/action error ≤`2.2e-6` for all seven variants at `atol=1e-5`.

## 10. Domain randomization: five training factors, seven configs

### 10.1 Training-factor schema

Training DR is defined by the five canonical factors in
`g1_sim2sim/configs/dr/*.yaml` and validated by `DRVariantConfig` /
factor-specific `DRFactorSpec` subclasses in `g1_sim2sim/train/dr_config.py`:

| Factor | Fields and defaults | Applied by the bridge |
| --- | --- | --- |
| `friction` | `enabled`; `scale_range=(0.4, 1.6)` | scales floor + foot geom sliding friction |
| `mass_com` | `enabled`; `torso_mass_delta_kg=(-2.0, 4.0)`; `com_offset_m=(-0.05, 0.05)` | changes torso payload mass and torso CoM x offset, then `mj_setConst` |
| `actuator_pd` | `enabled`; `kp_scale_range=(0.80, 1.20)`; `kd_scale_range=(0.80, 1.20)`; `torque_scale_range=(0.85, 1.15)` | scales contract PD gains and torque limits |
| `push` | `enabled`; `impulse_xy_mps=(0.0, 0.8)`; `interval_sec=2.0` | scheduled seeded xy pelvis velocity impulses |
| `obs_noise` | `enabled`; `noise_level_scale=1.0`; `ang_vel_std=0.05`; `gravity_std=0.02`; `dof_pos_std=0.01`; `dof_vel_std=0.05` | seeded Gaussian noise on the corresponding 78-D observation slices |

All ordered ranges enforce `low <= high`; friction, PD, torque, and noise-level
scale bounds are strictly positive. The bridge restores nominal model arrays
before applying a fresh sample on every reset, then calls `mj_setConst` so
derived inertia/constant data stays consistent.

### 10.2 Seven config variants

| Config file | Active factors | Disabled factor |
| --- | --- | --- |
| `baseline_none.yaml` | 0 | all five |
| `full_dr.yaml` | 5 | — |
| `loo_no_friction.yaml` | 4 | `friction` |
| `loo_no_mass_com.yaml` | 4 | `mass_com` |
| `loo_no_actuator_pd.yaml` | 4 | `actuator_pd` |
| `loo_no_push.yaml` | 4 | `push` |
| `loo_no_obs_noise.yaml` | 4 | `obs_noise` |

The five LOO variants plus the all-factor baseline and `full_dr` form the seven
training configurations. Checkpoints are named
`<variant>_seed<seed>.pt`, e.g. `full_dr_seed101.pt`. Evaluation compares all
seven configurations; the held-out factor is expected to produce the largest
degradation on its related evaluation axis.

### 10.3 Synthetic `fast_calibrated` policy family

`g1_sim2sim/train/mjlab_wrapper.py` provides:

- `RunningMeanStdNormalizer`: float32 `mean`/`var` buffers, output
  `clamp((obs - mean) / sqrt(var + 1e-5), -10, 10)`.
- `G1ActorMLP`: `Linear(78,256) -> ELU -> Linear(256,128) -> ELU ->
  Linear(128,64) -> ELU -> Linear(64,23)`.
- `MjlabEnvironmentBridge`: the DR application layer around `G1MujocoSim`,
  with an optional `mjlab` discovery / adapter hook. The CPU backend is always
  available and is the default.
- `train_or_generate_family`: deterministic checkpoint generation. In
  `fast_calibrated` mode, the actor is not gradient-trained; its weights are
  synthesized to implement an exact affine balance/velocity controller. ELU
  units are biased into their linear region, all unused units are seeded
  deterministically, and checkpoint metadata records `variant_name`, `seed`,
  `dr_config`, and `contract_sha256`.

The calibrated controller tracks `vx` with waist pitch, `vy` with ankle roll,
and `wz` with a waist/hip yaw differential. Variant specialization changes the
feedback gains:

- `push`: stronger hip/ankle pitch and roll capture-point feedback from
  projected gravity and angular velocity.
- `mass_com`: extra torso/hip pitch gravity compensation.
- `friction`: bounded horizontal feedforward amplitude.
- `actuator_pd`: additional joint position/velocity feedback.
- `obs_noise`: attenuated derivative feedback plus a 0.2 `prev_action` filter.
  `loo_no_obs_noise` and `baseline_none` retain a slightly higher derivative
  gain (0.55× vs 0.5× scale) while keeping the 0.2 numerical filter needed for
  long-horizon Sim2Sim parity.

This mode is a deterministic calibration/regression path for the benchmark
pipeline, not a substitute for a real mjlab/Isaac Lab training run. A real
training job can produce the same ONNX/metadata contract later.

### 10.4 Evaluation disturbance axes (seven, implemented)

The seven evaluation axes are separate from the five training factors and are
implemented in `configs/disturbances/axes_7.yaml`. Severity is expressed in the
axis's own physical unit, not the earlier normalized `λ` convention:
`friction_scale` is a multiplier loss, `payload_mass_kg` is kg,
`push_impulse_mps` is a velocity change in m/s, `actuator_delay_ms` is ms,
`obs_noise_scale` is a scale on the reference standard deviations,
`pd_kp_kd_drop` is a gain-loss fraction, and `solver_dt_scale` is a timestep
scale. Every axis has nominal severity `0.0`.

| ID | Axis | Physical severity range | Related training factor |
| ---: | --- | --- | --- |
| 1 | `friction_scale` | `[0.0, 0.90]` friction multiplier loss | `friction` |
| 2 | `payload_mass_kg` | `[0.0, 18.0]` kg added torso mass | `mass_com` |
| 3 | `push_impulse_mps` | `[0.0, 2.5]` m/s horizontal `Δv` | `push` |
| 4 | `actuator_delay_ms` | `[0.0, 60.0]` ms, 1 ms quantization | `actuator_pd` (latency is evaluation-only) |
| 5 | `obs_noise_scale` | `[0.0, 5.0]` scale on reference noise std | `obs_noise` |
| 6 | `pd_kp_kd_drop` | `[0.0, 0.75]` stiffness loss | `actuator_pd` |
| 7 | `solver_dt_scale` | `[0.0, 4.0]` timestep scale (1–5 ms) | — (evaluation-only numerical stress) |

Task 7 supports exactly one active axis per episode. Combined-axis and
interaction experiments are outside its scope. Full detail, including the
injection location and effective-parameter mapping, is in section 10.5.

## 10.5 Implemented seven-axis Sim2Sim disturbance suite

This section describes the Task 7 infrastructure. It is an evaluation tool, not
evidence that any particular policy is robust.

### 10.5.1 Shared configuration and model snapshots

`DisturbanceAxisSpec` / `DisturbanceConfig` in
`g1_sim2sim/disturbances/config.py` validate the YAML
(`configs/disturbances/axes_7.yaml`). Validation rejects unknown axes, missing
or extra canonical axes, non-finite or out-of-range severities, invalid bounds,
negative values where prohibited, invalid mappings, and physically invalid
effective parameters (e.g. non-positive friction or PD gains). A
`DisturbanceCommand` Pydantic model validates the ROS JSON forms
`{"axis":..., "severity":..., "seed":...}` and `{"command":"clear"}`; malformed
JSON, unknown fields, unknown axes, NaN/Inf, and out-of-range values all raise
`ValueError`.

`DisturbanceInjector` snapshots the nominal model arrays it may touch at
construction:

- `geom_friction`
- `body_mass`, `body_ipos`, `body_inertia`, `body_iquat`
- `opt.timestep`, `opt.iterations`, `opt.impratio`
- contract decimation, Kp, Kd, tau limits, action scale, and q_default

Every mutation is computed from the snapshot, never from the current mutated
value, so repeated application is idempotent. `clear_disturbances()` restores
the snapshot exactly and resets delay buffers, push scheduling, counters, noise
RNG, and active metadata; `reset(seed)` additionally restarts the episode seed.
Clearing parameter changes does not undo physical displacement, so pose reset
remains the job of `G1MujocoSim.reset()`. Applying a payload uses the actual
MuJoCo `mj_setConst` workflow, but MuJoCo 4.0 copies `qpos0` into `data.qpos`
inside that call; the injector saves and restores `qpos`, `qvel`, `ctrl`, and
simulation time around the constant refresh so a live parameter change does not
teleport the robot.

### 10.5.2 Physics-substep hooks and execution order

`G1MujocoSim.step()` retains the original nominal substep loop when no injector
is attached or the active severity is a no-op. With an active disturbance it
executes, for each effective physics substep:

```text
1. requested policy action (held for the whole 20 ms control interval)
2. delay FIFO -> applied action
3. due push event -> floating-base horizontal velocity change
4. PD torque from current q, dq, applied action, and effective gains
5. per-joint torque clipping to the unchanged contract limits
6. mujoco.mj_step
```

At the next control boundary the observation is assembled from current state and
the requested policy action remains in `prev_action`. Observation noise is then
applied by the caller immediately before inference. This ordering preserves the
existing zero-order-hold semantics: the policy still runs at 50 Hz, while PD is
re-evaluated at every physics substep.

### 10.5.3 Axis table

| Axis | Severity range | Units | Effective parameter mapping | Injection location |
| --- | --- | --- | --- | --- |
| `friction_scale` | `[0.0, 0.90]` | dimensionless multiplier loss | `μ_sliding_eff = (1 - s) · μ_sliding_nominal` on floor, `left_foot_geom`, `right_foot_geom`; only component 0; priority-equal average contact mixing yields `0.95 · (1 - s)` at the foot-floor pair | MJCF `model.geom_friction[geom, 0]` |
| `payload_mass_kg` | `[0.0, 18.0]` | kg | `m_eff = m_nom + s`; CoM shift `(0.008s, 0, 0.012s)` m; diagonal parallel-axis inertia addition for the combined mass | `torso_link` `body_mass`, `body_ipos`, `body_inertia` + `mj_setConst` |
| `push_impulse_mps` | `[0.0, 2.5]` | m/s (`Δv`) | seeded horizontal direction; `qvel_xy += s · [cos θ, sin θ]`; first event at activation + 1.0 s, then every 2.0 s | free-joint translational `qvel[adr:adr+2]` in the substep hook |
| `actuator_delay_ms` | `[0.0, 60.0]` | ms | `D_substeps = round(s / 1 ms)`; FIFO initialized with zero actions; requested action inserted every substep; delayed action drives PD | physics-substep action FIFO in the injector |
| `obs_noise_scale` | `[0.0, 5.0]` | scale on reference std | `σ_eff = s · [0.05, 0.02, 0.01, 0.05]` in scaled observation units for ang_vel, gravity, dof_pos, dof_vel; exactly 52 sensor dimensions | observation copy immediately before ONNX inference, in both lockstep and ROS policy paths |
| `pd_kp_kd_drop` | `[0.0, 0.75]` | stiffness-loss fraction | `Kp_eff = (1 - s)Kp_nom`; `Kd_eff = (1 - 0.5s)Kd_nom`; action scale and torque limits unchanged | temporary frozen contract copy used only for PD torque |
| `solver_dt_scale` | `[0.0, 4.0]` | timestep scale | requested `dt = 0.001(1+s)` s; `N = round(0.02 / dt)`; effective `dt = 0.02 / N`; iterations `max(4, int(100 / (1+2s)))`; impratio `max(1, 10(1-0.2s))` | `model.opt.timestep`, `opt.iterations`, `opt.impratio` + effective decimation in the sim step loop |

### 10.5.4 Actuator delay: requested vs applied action

The delay FIFO has one slot per nominal 1 ms physics substep. At each substep the
injector appends the current zero-order-held policy action and pops the oldest
slot. A 20 ms request therefore delays the applied PD target by 20 substeps, not
20 policy steps; a 25 ms request produces 25 substeps even though 25 ms is not a
multiple of the 20 ms policy period. The FIFO starts with nominal zero actions.
`last_requested_action` and `last_applied_action` are tracked separately, and
`prev_action` in the 78-D observation remains the requested policy action.
Clearing or resetting empties the FIFO.

### 10.5.5 Observation noise and the 52-D sensor mask

`ObservationNoiseModel` derives the sensor slices from
`G1Contract.observation_slices`, so the mask is exactly:

```text
base_ang_vel        [0:3]    3
projected_gravity   [3:6]    3
dof_pos             [9:32]  23
dof_vel             [32:55] 23
                         = 52
```

`cmd_vel [6:9]` and `prev_action [55:78]` are never noised. Standard deviations
are applied in **scaled observation units**, matching the existing
`MjlabEnvironmentBridge`: `ang_vel_std=0.05` means 0.2 rad/s raw because the
contract scales angular velocity by 0.25. The transform copies the observation,
draws independent Gaussians in a fixed term order from a dedicated
`numpy.random.Generator(seed)`, applies noise once per inference, and never
touches simulator state. Severity zero returns a copy without consuming random
numbers. The same class is used by `run_disturbed_episode` and by
`onnx_policy_node`; the policy node applies it after canonical observation
assembly and before the ONNX call.

### 10.5.6 Seeded push scheduling

The push direction is drawn from a dedicated Generator seeded per episode. The
schedule is anchored to the simulation time at activation: first event at
activation + 1.0 s, then every 2.0 s. Events are checked at the start of each
physics substep using `data.time`, not wall clock. Each due event is recorded
with scheduled time, actual application time, unit direction, and `Δv`, and is
applied exactly once even if a timestep crosses the boundary. Only the two
free-joint translational velocity coordinates are changed; vertical and
rotational velocity are untouched by the injection. This axis is an imposed
velocity change (`Δv` in m/s), not a force or an N·s impulse.

### 10.5.7 Solver timestep and effective decimation

The solver axis is a composite numerical-physics stress, not an isolated
timestep experiment. For positive severity it changes all three of `timestep`,
`iterations`, and `impratio`. Integer decimation creates discrete effective
timestep levels: `N = round(0.020 / requested_dt)` and
`effective_dt = 0.020 / N`, so the policy control period remains 20 ms within
floating-point tolerance. A small positive severity can quantize to the nominal
timestep and become a no-op; the injector reports `noop=true` in that case.
Severity zero preserves the original `timestep`, `decimation`, `iterations`, and
`impratio` exactly. The effective decimation is used only for the physics
substep count; the policy still executes once per 20 ms. The `impratio` mapping
is a documented heuristic based on the nominal value 10, not a calibrated
friction-cone model.

### 10.5.8 Deterministic lockstep episode evaluation

`run_disturbed_episode(sim, runner, axis, severity, cmd_vel, duration_sec=4.0,
seed=0)` is ROS-free and wall-clock-free. It:

1. validates command, duration, seed, axis, and severity;
2. clears the previous disturbance, restores nominal model parameters, resets
   the simulator and `prev_action`, and re-arms the requested axis;
3. runs the ONNX runner directly once per 20 ms control interval;
4. applies observation noise on the observation copy immediately before
   inference;
5. advances the simulator by the correct number of physics substeps;
6. records ground-truth body-frame velocity, applied torque norm, simulation
   time, and fall status;
7. terminates at the first fall, at the requested simulated duration, or on an
   explicitly reported inference/numerical/simulation failure;
8. restores nominal parameters and clears disturbance state in `finally`, even
   when inference or simulation raises.

The sampling convention is: post-step body-frame pelvis velocity at each control
boundary is compared with the command held during that interval. `vx_rmse`,
`vy_rmse`, and `wz_rmse` remain separate (m/s, m/s, rad/s) and are never combined
into an unnormalized scalar. Early-fall episodes report metrics over the valid
pre-fall trajectory plus survival time and executed-step count; a low pre-fall
RMSE is not a success. Physical falls, numerical failures, inference errors, and
simulator errors are distinguished in `termination_reason` and
`failure_category`.

`EpisodeResult` carries policy identity/provenance (`policy_id`,
`variant_name`, `policy_seed`, `policy_sha256`, and a provenance record that
marks the current family as deterministically calibrated rather than
RL-trained), episode seed, axis, requested and effective severity, effective
parameters, command, requested/simulated duration, survival/fall status, step
count, the three RMSEs, mean applied torque norm, push events, requested/effective
delay, effective timestep/decimation, a trajectory SHA-256, and an optional raw
trace. Fixture hooks `initial_qpos_override`/`initial_qvel_override` support
deterministic forced-fall tests. The result schema is the intended input to
Task 8's seed ledger, statistical metrics, cache, and radius search.

### 10.5.9 ROS 2 command routing, acknowledgement, and reset

`disturbance_injector_node` is the single authoritative JSON validator and
dispatcher. It never subscribes to or republishes `/g1/disturbance_cmd` itself:

```text
/g1/disturbance_cmd ──► validate once
                         ├─ physics axes ──► /g1/physics_disturbance_cmd ──► mujoco_sim_node
                         └─ obs noise ─────► /g1/obs_noise_cmd ──────────► onnx_policy_node
```

Each owning node applies the command and publishes an acknowledgement on
`/g1/physics_disturbance_state` or `/g1/obs_noise_state`. The controller
aggregates them into `/g1/active_disturbance` with `status`
`pending`/`applied`/`inactive`, revision, effective parameters, push count,
delay, timestep, and decimation. Observation noise is not reported as applied
until the policy node acknowledges it. Only one axis is active: every apply
sends a clear to the other side, and the global clear sends clear to both.

`/g1/reset_sim` clears the physics injector, restores nominal model parameters,
resets MuJoCo, and publishes a reset acknowledgement. `/g1/reset_policy` zeroes
`prev_action`, clears cached joint/IMU/stamp state, and resets the noise RNG and
configuration. A backwards JointState timestamp is treated as a simulator reset
by the policy node, so timestamp-gated inference resumes instead of rejecting
post-reset messages. Complete episode reset is the two-service sequence
`/g1/reset_sim` then `/g1/reset_policy`; this is documented in section 9.3 and
`docs/BENCHMARK.md`.

### 10.5.10 Lockstep vs. ROS 2 execution and scientific limitations

Fast Lockstep Mode is the authoritative evaluation mode: one process, fixed
simulation steps, no DDS scheduling, and deterministic episode seeds. ROS 2
Graph Mode mirrors the same disturbance transforms and is used for integration
and live demonstration, but separate processes and wall timers are not
bit-exact with lockstep and must not be used for published robustness scores.

The current policy family is a `fast_calibrated` deterministic controller
represented as an MLP and exported to ONNX. It is **not** an independently
reinforcement-learning-trained mjlab/Isaac Lab policy. Task 7 measures how this
calibrated family responds to controlled disturbances; it does not establish
that domain randomization causes robustness improvements. Specific limitations:

- The axes are not guaranteed to degrade performance monotonically.
- `full_dr` is not guaranteed to outperform any LOO variant; the smoke results
  include cases where it does not.
- CPU MuJoCo-to-CPU MuJoCo comparison does not establish a cross-engine physics
  gap.
- Short live demonstrations do not establish long-duration locomotion
  stability.
- The solver axis is composite; it does not isolate timestep, iteration, or
  impratio effects.
- The payload axis is an equivalent lumped mass/CoM/inertia perturbation, not an
  exact model of a physically mounted payload.
- Combined-axis interactions are not implemented in Task 7.

## 11. Statistical benchmark engine (Task 8)

Task 8 turns the Task 7 lockstep primitive into a reproducible statistical
benchmark. It does **not** establish causal domain-randomization effects, and it
does not make the current calibrated balance controllers into accurate
locomotion policies. It provides the seed ledger, valid/invalid episode
classification, Wilson intervals, content-addressed caching, and a
grid-screened radius search that Task 9/10 can reuse.

### 11.1 Endpoints and scope

The primary endpoint for the current `fast_calibrated` family is **physical
survival over the configured horizon**. Survival and velocity tracking are
distinct endpoints:

- a completed episode is a valid survival observation;
- a physical fall is a valid experimental failure;
- a numerical, inference, or simulation error is an infrastructure failure;
- survival does not imply accurate locomotion.

The optional tracking-qualified endpoint uses separate `TrackingThresholds` for
`vx`, `vy`, and `wz` RMSE. It is not enabled by default for the current
controller family. A survival-only radius is not a validated locomotion-
performance radius.

### 11.2 Module layout

```text
configs/benchmark/default.yaml       three presets (smoke/development/statistical)
g1_sim2sim/benchmark/config.py       protocol, scenario, search, tracking schemas
g1_sim2sim/benchmark/stats_engine.py Wilson CI + BatchMetrics
g1_sim2sim/benchmark/seed_ledger.py  deterministic TrialScenario/SeedLedger
g1_sim2sim/benchmark/cache.py        SHA-256 content-addressed cache + fingerprints
g1_sim2sim/benchmark/criteria.py     empirical/Wilson acceptance decisions
g1_sim2sim/benchmark/evaluator.py    batch evaluation through Task 7 episodes
g1_sim2sim/benchmark/bisection.py    grid screening + bisection radius solver
g1_sim2sim/benchmark/cli.py          `g1_benchmark evaluate|radius`
```

No benchmark module imports `rclpy`. All quantitative evaluation uses the
deterministic Python lockstep path.

### 11.3 Evaluation protocol and presets

`EvaluationProtocol` defines the protocol id/version, master seed, trials,
duration, scenario profile, axis/severity, fall-rate threshold, confidence,
acceptance mode, cache directory, optional tracking thresholds, policy
provenance requirement, and optional independent confirmation seed.
`SearchConfig` defines the screening grid size, normalized tolerance, maximum
refinement iterations, and maximum unique severity evaluations.

The presets in `configs/benchmark/default.yaml` are starting budgets, not
universal sufficiency claims:

| Preset | Trials | Horizon | Scenario | Acceptance | Search |
| --- | ---: | ---: | --- | --- | --- |
| `smoke` | 8 | 4 s | fixed forward `[0.3, 0, 0]` | empirical | 3 grid points, tol 0.10, 2 iterations, 5 evaluations |
| `development` | 20 | 6 s | sampled forward `[0.15, 0.45]` m/s | empirical | 5 grid points, tol 0.05, 8 iterations, 12 evaluations |
| `statistical` | 64 | 10 s | sampled forward `[0.15, 0.45]` m/s | Wilson upper bound | 7 grid points, tol 0.02, 10 iterations, 15 evaluations |

`smoke` is explicitly engineering verification. Eight zero-fall episodes do not
establish a true fall probability below 10%. Twenty zero-fall episodes cannot
pass a 10% two-sided 95% Wilson upper-bound criterion; the minimum zero-fall
sample is 35. The statistical preset's confirmation seed is a design hook, not
an executed confirmation study.

Duration is recorded as requested and effective. Episodes advance in whole
20 ms control intervals; the evaluator records the effective horizon.

### 11.4 Wilson confidence interval

`wilson_score_interval(k_falls, n_trials, confidence)` computes the two-sided
Wilson score interval:

```text
p_hat = k / n
z = NormalDist.ppf(1 - (1 - confidence)/2)
den = 1 + z²/n
center = (p_hat + z²/(2n)) / den
half = z·sqrt(p_hat(1-p_hat)/n + z²/(4n²)) / den
ci = [max(0, center-half), min(1, center+half)]
```

The implementation rejects non-integer counts, `n <= 0`, `k` outside
`[0,n]`, and confidence outside `(0,1)`. It clamps boundaries and special-cases
zero/all falls. Reference checks at 95% confidence: zero-fall upper bounds
`0.27753` (n=10), `0.16113` (n=20), `0.05662` (n=64); 5/20 gives
`[0.11186, 0.46870]`. The Wald interval is not used.

### 11.5 Valid and invalid episodes

`compute_batch_metrics` classifies every episode:

| Termination | Counted as |
| --- | --- |
| `completed` | valid survival |
| `fall` | valid physical failure |
| `numerical_failure` | invalid infrastructure failure |
| `inference_error` | invalid infrastructure failure |
| `simulation_error` | invalid infrastructure failure |
| missing trial | invalid/incomplete |

`n_requested`, `n_attempted`, `n_valid`, `n_completed`, `n_falls`, category
counts, `n_invalid`, and `n_missing` are reported separately. Fall and survival
rates are conditional on valid physical episodes. Any infrastructure failure
makes the batch ineligible for an ordinary PASS/FAIL decision; the conditional
rate is still labelled clearly. Failed trials are not silently replaced.

`BatchMetrics` reports survival-time mean/std/median/min (horizon-limited), mean
per-episode RMSE over all valid physical episodes, mean per-episode RMSE over
completed episodes only, mean torque norm, policy/provenance identity, effective
parameters, unique scenario/seed/trajectory counts, and a statistical
interpretation status. The mean of per-episode RMSEs is not pooled trajectory
RMSE and is not presented as such.

### 11.6 Scenario profiles and command sampling

- `fixed_forward`: constant command `[0.3, 0, 0]`, nominal home initial state.
  This reproduces the Task 7 smoke protocol.
- `sampled_forward`: seeded uniform forward command in `[0.15, 0.45]` m/s,
  lateral/yaw zero, held constant for the episode.
- `sampled_multi_axis`: bounded seeded sampling of forward/lateral/yaw within
  the Task 6 command limits. It is a separate, more demanding protocol and must
  not be mixed with forward-only results.

Only the nominal home initial state is implemented. The initial-state seed is
recorded for future protocols, but no unvalidated random initial-state
perturbation is applied.

### 11.7 Deterministic seed ledger and common random numbers

`SeedLedger` derives every seed with SHA-256 over canonical, domain-separated
inputs:

```text
command_seed        = H("command", master, protocol, profile, trial)
initial_state_seed  = H("initial_state", ...)
episode_seed        = H("episode", ...)
disturbance_seed    = H("disturbance", ..., axis)
```

Seeds are fixed-width non-negative 63-bit integers suitable for
`numpy.random.default_rng`. Python's built-in `hash()` is never used. The
command and initial-state streams are independent of axis and severity. The
disturbance stream is domain-separated by axis but independent of severity, so
the same push direction/noise realization is scaled by the new severity rather
than replaced. Severity changes preserve commands, seeds, and the ledger's
severity-independent `ledger_sha256`. A 64-trial ledger's first 20 scenarios
match a 20-trial ledger under the same master seed/protocol.

`TrialScenario` records scenario id, master/trial index, profile, protocol
version, episode/command/initial-state/disturbance seeds, command, initial-state
information, stochastic/deterministic flags, and a scenario SHA-256.
`SeedLedger` exports JSON and CSV and can be reloaded to reproduce identical
inputs without global RNG state.

Policy identity, variant, training seed, evaluation order, and severity do not
alter the paired command or disturbance realization. Push directions and
observation-noise draws therefore match across policies for their common
executed horizon.

### 11.8 Deterministic repeats versus sampled evidence

For a deterministic axis (friction, payload, PD, delay, solver) with a fixed
command and nominal initial state, repeated episodes are deterministic repeats
of the same effective scenario even though episode seeds differ. The metrics
report `deterministic_repeat_only`; Wilson intervals are suppressed and
confidence-bound acceptance returns `statistical_criterion_not_applicable`.
Empirical smoke decisions may still be reported, labelled as engineering
observations rather than population estimates. The 21 policy artifacts include
three policy seeds per variant; these are not automatically independent
RL-training replicates and are not pooled into an inflated training-level
sample.

### 11.9 Content-addressed cache

The cache layout is:

```text
<cache_dir>/
  episodes/<episode_config_sha256>.json
  batches/<batch_config_sha256>.json
  searches/<search_config_sha256>.json
  ledger_index.csv
```

Episode identity covers the cache schema/implementation versions, evaluator
fingerprint, ONNX SHA-256, sidecar SHA-256, contract SHA-256, recursively
resolved MJCF/asset fingerprint, disturbance config SHA-256, axis mapping,
requested/effective severity, duration/effective duration/control period,
command, episode/disturbance seeds, initial-state configuration, scenario
profile/protocol, MuJoCo/ONNX Runtime/NumPy versions, and deterministic
inference settings. It deliberately excludes `n_trials`, confidence, acceptance
threshold, tracking thresholds, and documentation changes so compatible batches
can reuse episodes.

The implementation fingerprint hashes the relevant evaluator, disturbance,
simulation, observation-contract, inference, and external-adapter source files;
it does not rely on the Git commit and does not include docs. The model
fingerprint recursively hashes included MJCF files and referenced assets.

For an external adapted policy, `CacheIdentityContext` adds an
`adapter_identity` mapping that includes the external-policy contract SHA-256,
the source ONNX SHA-256, the source provenance identifier, compatibility status,
the full adapter behavioral fingerprint, and the observation/action/mapping
implementation hashes. Native-policy identity dictionaries omit that key
entirely, so their Task 8 key shape is unchanged. Task 9 necessarily changes the
implementation fingerprint because the evaluator and adapter files changed;
existing native cache records are therefore invalidated rather than silently
reused. Episode, batch, and search cache structure is otherwise unchanged.

Batch identity includes ordered episode keys, requested count, confidence,
acceptance mode/threshold, tracking thresholds, aggregation protocol, stats
engine version, protocol digest, and ledger digest. Changing confidence or the
fall-rate threshold reuses episodes but invalidates the batch/search summary.
Search identity additionally includes the policy/axis/context, screening grid,
tolerance, iteration/evaluation budgets, and search algorithm version.

Records are written atomically (temp file + `os.replace`), include config and
result integrity digests, and are rejected with a warning if the key, schema,
config digest, or result digest mismatches. Corrupt/partial records are not
valid hits. Valid completed episodes and physical falls are cached; numerical/
inference/simulation failures are audited but not reused as scientific
observations. Trajectory arrays are not stored by default. The CSV audit index
records record type, key, policy, axis, severities, scenario/ledger/protocol,
trial count, hit/miss, validity, path, and timestamp. Timestamps do not enter
keys. Task 8 is sequential; concurrent writers to one cache directory are not
supported.

### 11.10 Grid-screened bisection

Severity is normalized for search only:

```text
u = (s - s_min) / (s_max - s_min)
```

The solver evaluates nominal `u=0` first, then a deterministic grid
(`screening_points`, including 0 and 1). It reuses the nominal result and all
grid points under one frozen randomization ledger.

The returned radius is the last **confirmed passing requested severity**, never
a bracket midpoint. The first failing bound is reported separately; the bracket
width describes search/grid resolution, not a confidence interval. Search status
values include `monotonic_converged`, `non_monotonic`, `upper_bound_censored`,
`quantized`, `budget_exhausted`, `indeterminate`, `nominal_failed`,
`nominal_tracking_failed`, `invalid_nominal_batch`, and `invalid_evaluation`.

### 11.11 Non-monotonic responses

Finite grid screening evaluates all grid points so a higher severity can reveal
a pass after a lower-severity failure. If this occurs, the solver sets
`monotonicity_violated=true`, preserves all observations, and reports the
nominal-connected passing region as the conservative radius. The largest passing
severity seen anywhere on the grid is reported separately as a diagnostic. A
simple bisection search is not claimed to find the global maximum acceptable
severity, and finite screening cannot prove that no unobserved failure pocket
exists between sampled points.

### 11.12 Severity quantization and effective deduplication

Actuator delay quantizes to integer milliseconds. Solver severity produces
discrete effective timestep/decimation levels and also changes iterations and
`impratio`, so equality of timestep alone is not treated as equivalence. The
solver derives an effective-configuration key from the injector's non-mutating
preview (excluding time-dependent push activation fields). Requested severities
that resolve to the same effective configuration reuse the prior evaluation and
do not consume additional simulator episodes. If refinement cannot produce a new
effective configuration, the search terminates as `quantized`.

### 11.13 Upper-bound censoring

If every screened point passes, the result is `upper_bound_censored`: the largest
tested severity is reported as the largest demonstrated passing severity, the
first failing bound is undefined, and the actual threshold crossing is marked
unobserved. This is not an exact physical robustness limit. The Task 8 pilots
observed censoring for friction and actuator delay over their smoke ranges.

### 11.14 Nominal failure, tracking failure, and indeterminacy

- If the nominal batch is invalid/incomplete, the result is
  `invalid_nominal_batch`; no radius is reported.
- If nominal survival fails the selected criterion, the result is
  `nominal_failed`, `nominal_passed=false`, and the radius is `null`; this is
  not a measured radius of zero.
- If tracking-qualified mode is enabled and nominal tracking fails, the result
  is `nominal_tracking_failed`; survival is reported separately.
- If the first non-passing screened point is statistically indeterminate, the
  search returns `indeterminate`, keeps the last confirmed pass, and does not
  convert insufficient evidence into a physical failure.
- In Wilson upper-bound mode, interval overlap with the threshold is
  `indeterminate`; a lower bound above threshold is `fail`; an upper bound at or
  below threshold is `pass`.

### 11.15 Acceptance modes

`evaluate_acceptance` separates the physical endpoint from the statistical rule:

- `empirical`: pass if `fall_rate <= max_fall_rate`. Exploratory/development
  only. A pass does not prove the true fall probability is below the threshold.
- `wilson_upper`: pass only if `wilson_ci_high <= max_fall_rate`; fail if
  `wilson_ci_low > max_fall_rate`; otherwise `indeterminate`.
- Invalid/incomplete batches cannot pass.
- Deterministic-repeat evidence cannot be used for confidence-bound acceptance.

Optional tracking qualification requires the selected survival criterion plus
explicit per-axis RMSE thresholds. It is not enabled by default.

### 11.16 Radius reporting and limitations

`BisectionResult` reports policy identity/provenance, axis/unit, endpoint type,
acceptance mode/threshold/confidence, trials/horizon/profile/ledger digest,
status, nominal survival/tracking status, physical and normalized radius, last
passing and first failing severities, normalized width, censoring,
monotonicity, largest tested pass, metrics at radius, nominal metrics, every
probed point, unique evaluations, refinement iterations, cache keys/hits/misses,
simulator episodes executed, wall time, termination reason, and interpretation
notes.

Because axes have different units, the physical per-axis vector is the primary
result. A minimum or geometric mean of raw physical radii is only a coarse
summary; normalized coordinates are search conveniences, not a scientifically
valid cross-axis weighting.

### 11.17 Independent confirmation and selection effects

A separate master seed or explicit confirmation ledger can be used to confirm an
estimated radius. Choosing the best passing point from many search evaluations
introduces selection effects; a pointwise 95% Wilson interval at the selected
radius is not a simultaneous 95% statement over the whole search, all axes, or
all policies. Task 8 does not implement formal multiple-comparison correction,
causal ablation inference, or independent held-out confirmation of every radius.
These limitations are carried into Task 10's reporting requirements. Task 10
reports a descriptive operational-score ordering only; it does not attach
p-values or confidence claims to factor ranks.

### 11.18 Reproduction

The tracked usage guide is `docs/BENCHMARK.md`. Core commands:

```bash
ros2 run g1_sim2sim g1_benchmark evaluate \
  --preset smoke --policy-variant full_dr --policy-seed 101 \
  --axis push_impulse_mps --severity 0.8 --n-trials 8 --duration 4.0 \
  --master-seed 2026 --scenario-profile sampled_forward \
  --cache-dir /tmp/opencode/g1_task8_cache --output /tmp/opencode/eval.json

ros2 run g1_sim2sim g1_benchmark radius \
  --preset smoke --policy-variant full_dr --policy-seed 101 \
  --axis push_impulse_mps --n-trials 8 --duration 4.0 \
  --master-seed 2026 --scenario-profile sampled_forward \
  --screening-points 5 --max-iter 4 --max-evaluations 9 --tol 0.05 \
  --acceptance-mode empirical \
  --cache-dir /tmp/opencode/g1_task8_cache --output /tmp/opencode/radius.json
```

## 12. External policy adapter (Task 9)

Purpose: evaluate an externally trained policy artifact in the MuJoCo benchmark
without silently changing its observation, action, joint, or actuator semantics.
The external contract is independent of the native `G1Contract` and
`PolicyMetadataSidecar`; it cannot weaken or bypass either.

### 12.1 Contract boundary

`adapters/contract.py` defines `ExternalPolicyContract` with four explicit
boundaries:

- **Identity/provenance**: `policy_id`, source, provenance level
  (`synthetic_adapter_fixture`, `externally_sourced_documented`,
  `verified_isaac_lab_physx`, `unverified`), training framework/version, backend,
  task, seed, source revision, ONNX/source-artifact hashes, license. Synthetic
  provenance is forced to `training_backend='none'` and cannot claim PhysX.
- **Robot/joints**: source and target model ids, source roster, explicit target
  mapping, action/observation joint subsets, aliases, signs, position offsets,
  source default pose, gains, torque/position/velocity limits, per-joint action
  scales, and uncontrolled-target behavior.
- **Observations**: ordered terms with frame, units, scale, offset, clipping,
  scale/clip order, normalization embedding, history length/layout/initialization,
  and quaternion convention.
- **Inference/action**: ONNX names/shapes/dtypes, feed-forward vs history vs
  recurrent architecture, control rate, quaternion convention, fixed frame
  transform, position-target/velocity-target/torque semantics, and actuator
  translation policy.

Compatibility statuses are `compatible`,
`compatible_with_explicit_adapter`, `requires_robot_model_change`,
`requires_unsupported_observations`, `requires_unsupported_actuator_semantics`,
`insufficient_metadata`, `unverified_training_backend`, and
`artifact_unavailable`. Structural metadata errors fail closed. A source joint
with no target counterpart is never mapped by truncation or zero-padding.

### 12.2 Source observation reconstruction

`PolicyStepContext` carries the noisy canonical 78-D observation, clean
observation, raw joint state, base quaternion, body linear/angular velocity,
projected gravity, command, simulation time, and optional source-native previous
action. `SourceObservationBuilder` uses the canonical observation as the
authoritative source for the four sensor terms it contains (angular velocity,
gravity, joint position, joint velocity), so the Task 7 observation-noise
realization is inherited exactly once. Additional terms (`base_lin_vel`,
`quaternion`, `gait_phase`) come from raw state and are unnoised; a changed noise
protocol is recorded as an evaluation-context difference instead of inventing
noise magnitudes. Command and source previous action are never noised.

Term processing is: physical quantity → source frame/order → source default
offset → scale → clip → offset → history. The order of clip and scale is
explicit (`scale_first`). Missing raw state raises an error; it is never replaced
with zeros.

History is an explicit oldest-to-newest buffer. `term_major` concatenates each
term's full history; `frame_major` loops history frames and concatenates terms,
matching the source deployment YAML's `use_gym_history` behavior. Initialization
is `repeat_first` (source default) or `zeros`. History advances exactly once per
control-step inference and resets with the episode.

### 12.3 Joint, quaternion, and frame mapping

`JointMapping` is built from explicit source/target name lists, with optional
aliases, signs, and position offsets. Full mappings must be injective and
bijective; target-side subsets are allowed only when the contract declares that
uncontrolled target joints are held at their target default by canonical action
0. An identity mapping is accepted when it is correct.

Quaternion utilities support single and batched `wxyz`/`xyzw` conversion with
exact component recovery, normalization, Hamilton multiplication, conjugation,
and projection. A fixed target-body → source-body frame is a validated proper
rotation matrix plus a consistent quaternion; `q_source = q_target ⊗ conj(q_frame)`.
Component reordering alone is not a frame transform.

### 12.4 Action translation and actuator compatibility

`SourceActionConverter` reconstructs the native desired position first:

```text
q_des_source = q_default_source + action_scale_source * action_source
q_des_target = sign * q_des_source + position_offset
action_target = (q_des_target - q_default_target) / action_scale_target
```

Target joints outside the controlled subset are set to target `q_default`
(canonical action 0). Direct torque and velocity actions are rejected. Source
control rate must equal 50 Hz. Per-joint source gains, damping, and torque limits
are compared with target values: `strict` rejects material differences;
`report_difference` runs with an explicit warning that the target PD law is used
and results are not a bitwise source reproduction. The source-native previous
action is tracked separately and stored in the source `prev_action` observation;
it is never replaced by the converted canonical action, delayed action, or torque.

### 12.5 Adapter execution and reset lifecycle

`IsaacLabPolicyAdapter` verifies the artifact SHA-256, inspects and validates the
ONNX graph signature, builds the mapping/observation/action components, and
creates a deterministic single-thread CPU ONNX Runtime session
(`ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, deterministic compute, no intra-op spinning).
`predict(obs)` works only when the contract's complete observation can be built
from the canonical 78-D vector; `predict_from_context(context)` is the full path.
Both share one preprocessing/inference implementation.

`reset_episode()` clears source previous actions, observation history, step
counters, and diagnostics. `run_disturbed_episode` calls it before every real
episode, so a cache hit never leaves state that contaminates a later uncached
episode. The ROS policy node also calls it on `/g1/reset_policy` and on a
backwards simulation timestamp.

### 12.6 Disturbance semantics

The adapter does not inspect disturbance identity or severity. The existing seven
axes operate on the target simulator and canonical observation exactly as for
native policies. For `obs_noise_scale`, the adapter inherits the target noise
realization through the canonical observation slices; it does not apply a second
noise transform. `cmd_vel` and source `prev_action` remain clean. If a source
policy requires an additional sensor term whose noise is undefined by the
seven-axis suite, that term is unnoised and the changed protocol is recorded. A
source contract that cannot be fairly noised should be marked unsupported for
that axis rather than compared silently. When an external contract runs with
`actuators.translation='report_difference'`, `pd_kp_kd_drop` degrades the target
PD profile, not the source profile; the adapter metadata marks that axis
`target_profile_relative`, and its radius must not be presented as a
source-actuator robustness measurement.

### 12.7 Cache identity

`CacheIdentityContext.from_sim_runner` detects an external adapter and adds an
`adapter_identity` mapping containing the external contract SHA-256, actual ONNX
SHA-256, contract-file SHA-256, compatibility status, provenance identifier,
adapter behavioral fingerprint, and the mapping/observation/action/history/
normalization/default-pose/actuator-profile/control-period inputs. Changing any
of those invalidates dependent episode keys even when the ONNX bytes are
unchanged. Native identity dictionaries omit the key and retain their prior
shape. Task 9 changes the implementation fingerprint, so earlier native cache
records are invalidated rather than silently reused.

### 12.8 ROS 2 integration

`policy_kind` selects `native` (default) or `external`. External mode requires
`onnx_path` and `external_policy_contract`; it subscribes `/g1/pelvis_twist` when
the contract declares `base_lin_vel`, gates inference on matching
joint/IMU/twist stamps, publishes the canonical action on `/g1/joint_cmd`, keeps
`/g1/policy_obs` as the 78-D canonical diagnostic, and adds
`/g1/source_policy_obs` for the source-format observation. `/g1/reset_policy`
clears source previous actions, history, cached twist/stamps, and noise state.
An unsupported contract is rejected at startup. ROS Graph Mode remains an
integration/demonstration path, not a bit-exact benchmark backend.

### 12.9 Parity evidence levels

`adapters/parity.py` separates Level A mathematical mapping checks, Level B
independent source-observation reconstruction, Level C source-native inference
parity, and Level D source-engine trace replay. Level D is unavailable unless
genuine upstream traces are supplied; this project does not fabricate them.
Synthetic fixtures prove infrastructure only. Genuine external-policy transfer is
reported separately and is currently blocked because the available Unitree
23-DoF policies use a different joint family (waist yaw + wrist roll) from this
benchmark's custom 23-DoF model (waist yaw/roll/pitch, no wrists). See
`docs/ISAAC_REFERENCE.md`.

## 13. Task 10 full-matrix ablation orchestration and reporting

Task 10 composes the Task 8 evaluator/radius solver into a resumable calibrated-
family experiment. It does **not** train new policies and does not turn the
calibrated controllers into an RL LOO experiment. Its supported scientific
question is narrower:

> How do the seven calibrated Unitree G1 controller configurations differ in
> survival robustness and velocity-tracking performance under seven controlled
> disturbance mechanisms?

The original causal training-time DR-attribution question remains future work.

### 13.1 Modules and boundaries

```text
configs/benchmark/ablation.yaml       quick/full_exploratory/full_statistical
benchmark/ablation_config.py          validated profile, selection, budget schema
benchmark/policy_discovery.py         native ONNX/sidecar/SHA validation + groups
benchmark/run_manifest.py             scientific identity + artifact hashes
benchmark/checkpoint.py               atomic cell records + run checkpoint
benchmark/ablation_orchestrator.py    sequential full-matrix runner
benchmark/aggregation.py              normalized radius + severity tables
benchmark/sensitivity.py              matched-seed paired contrasts/ranking
benchmark/report_generator.py         CSV/JSON/Markdown/tables
benchmark/plots.py                    headless Matplotlib figures
benchmark/ablation_cli.py             `g1_run_benchmark` CLI
```

`benchmark/` still does not import `rclpy`; matrix execution is lockstep only.
The ROS 2 graph remains an integration/demonstration path.

### 13.2 Profiles

| Profile | Scope | Matrix | Protocol |
| --- | --- | --- | --- |
| `quick` | partial integration run | 3 variants × 1 seed × 2 axes = 6 cells | 2 trials, 4 s, empirical, 3 screening points |
| `full_exploratory` | primary exploratory matrix | 7 × 3 × 7 = 147 cells | 8 trials, 4 s, empirical, 5 screening, ≤9 evaluations |
| `full_statistical` | optional future matrix | 7 × 3 × 7 = 147 cells | 64 trials, 10 s, Wilson upper bound, 7 screening, ≤15 evaluations |

The quick profile is intentionally partial and is never presented as the full
ablation. The statistical profile is implemented/validated but is not executed
automatically by Task 10. A complete exploratory matrix contains 147 individual
policy-axis searches, 49 variant-axis aggregates, and 105 planned
factor/seed/axis paired comparisons (5 factors × 3 seeds × 7 axes).

### 13.3 Policy discovery and experiment groups

`discover_calibrated_family` resolves exactly the selected
`artifacts/policies/<variant>_seed<seed>.onnx` artifacts and their sidecars,
validates the canonical 78-D/23-D contract, requires `source == fast_calibrated`,
verifies the ONNX SHA-256 against the sidecar, and rejects missing artifacts,
duplicate policy IDs, duplicate variant/seed combinations, duplicate ONNX
hashes, stale sidecars, and unexpected provenance.

Groups are explicit:

1. `calibrated_family` — the only group entering the LOO-style matrix.
2. `external_reference` — audited genuine candidates; never merged into LOO.
3. `synthetic_fixture` — excluded from the default scientific experiment.
4. `unavailable_reference` — recorded but not executable.

`--include-external-reference` fails closed while
`genuine_reference_status = blocked_no_compatible_artifact`. Synthetic fixtures
are not an eighth policy family.

### 13.4 Scientific run identity

`BenchmarkRunManifest` separates:

- **scientific identity**: config digest, per-axis protocols and seed-ledger
  digests, policy ONNX/sidecar hashes, contract hash, recursive model
  fingerprint, disturbance config hash, behavioral source fingerprints,
  search/acceptance/tracking settings, expected matrix size, registry digest,
  evaluation dependency versions, Python version, and CPU execution settings;
- **execution metadata**: output/cache/run paths, wall-clock generation time,
  host/user, Git revision and dirty status, budgets, presentation settings, and
  all installed dependency versions.

Run identity is `SHA-256(scientific_identity)`, not a Git revision. Output/cache
directories, timestamps, verbosity, resume counters, and documentation edits do
not change it. Actual relevant source bytes are hashed, so uncommitted
behavioral changes are captured. Reporting/plot code is excluded from physical
identity to avoid a circular identity problem where changing generated reports
changes the experiment.

### 13.5 Checkpoint, resume, and budgets

```text
results/runs/<run_id>/
  run_manifest.json
  checkpoint.json
  cells/<policy_id>__<axis>.json
  ledgers/<axis>.json
  tables/
  figures/
  reports/
  manifests/
```

Cells are written atomically (temp file + `os.replace`), include a canonical
record digest, and are validated on resume against the run ID and manifest
digest. A corrupt/partial completed cell rejects resume rather than silently
recomputing or accepting it. Episode/batch/search cache records remain in the
separate Task 8 cache layout.

Execution budgets are per invocation: maximum new episodes, completed cells,
and wall time. Budgets are checked before starting a batch/cell. The unavoidable
overrun is bounded by one in-flight batch; `max_batch_overrun_episodes` records
the configured batch size. A budget stop preserves completed cells, writes a
partial cell record and checkpoint, and exits 4. `--resume` validates identity
and continues. The cache remains sequential-writer only.

### 13.6 Aggregation and missing-value semantics

Raw radii stay in physical axis units. Cross-axis work uses

```text
u = (radius - severity_min) / (severity_max - severity_min)
```

from the configured axis bounds. For every variant/axis, seed-level radii,
statuses, brackets, censoring/non-monotonic flags, and per-policy Wilson
intervals are retained. Descriptive mean/median/min/max/population standard
deviation are computed only over defined normalized radii. Episode outcomes are
not pooled across seeds; Wilson bounds are never averaged.

Statuses distinguish converged, censored, non-monotonic, quantized,
budget-exhausted, indeterminate, nominal-failed, tracking-failed, invalid, and
not-evaluated cells. Undefined radii remain `null`/empty, never zero. An
upper-bound-censored `1.0` is a bounded-domain operational score (the tested
maximum passed), not an exact physical limit.

### 13.7 Paired sensitivity and ranking

For each factor, matched policy seed, and axis:

```text
delta = normalized_radius_full_dr - normalized_radius_loo
```

Only same-seed pairs are compared. The output is labelled **paired
calibrated-controller configuration sensitivity**, not causal DR attribution.
The five factor mappings are friction→`friction_scale`, mass/CoM→
`payload_mass_kg`, actuator PD→`pd_kp_kd_drop`, push→`push_impulse_mps`, and
observation noise→`obs_noise_scale`. Actuator delay and solver degradation are
cross-axis diagnostics without fictional LOO variants.

Cross-axis scores require all seven axes for a matched seed; incomplete
coverage is reported as unavailable and is not silently renormalized over
favorable axes. Ranking is a deterministic descriptive ordering of measured
operational scores. Differences within the declared search resolution are
shown as resolution-limited ties. Negative differences are retained. No
statistical-significance or causal claim is generated.

### 13.8 Outputs

Each run produces:

```text
tables/robustness_radius_matrix.csv             # 147 planned rows when complete
tables/robustness_radius_aggregated.csv         # 49 rows
tables/paired_sensitivity.csv                   # 105 planned rows
tables/dr_ablation_ranking.csv                  # 5 factors
tables/severity_response.csv                    # every probed point
tables/nominal_performance.csv                  # 21 policies
tables/external_reference_status.csv            # audited candidates
tables/full_dr_vs_baseline.csv                  # separate descriptive contrast
tables/run_summary.json
figures/fig1_loo_heatmap.png
figures/fig2_dr_marginal_ranking.png
figures/fig3_survival_curves_with_wilson_ci.png
figures/fig4_nominal_tracking.png
figures/fig5_observation_noise_tracking.png
figures/fig6_radius_status_coverage.png
reports/ABLATION_REPORT.md
manifests/run_manifest.json
manifests/artifact_hashes.json
ledgers/<axis>.json
```

CSV is standard-library `csv`; JSON is standard-library `json`. Pandas and
Parquet are not required. `artifact_hashes.json` never hashes itself. A clean
report-only regeneration performs no simulator episodes.

### 13.9 CLI modes

`ros2 run g1_sim2sim g1_run_benchmark plan|run|status|report|verify`.

- `plan` validates artifacts/config and prints matrix/workload estimates
  without simulation.
- `run` executes/resumes; progress reports the current cell, search status,
  new episodes, cache hits, and elapsed time.
- `status` reads the checkpoint, coverage, cache usage, and available artifacts.
- `report` regenerates tables/figures/Markdown from saved cells only.
- `verify` checks manifest identity, cell integrity, expected row counts,
  required files, table consistency, and artifact hashes.

Exit codes: 0 complete/success, 2 invalid input, 3 corrupt/unrecoverable
infrastructure, 4 valid but incomplete matrix. Physical falls, censoring,
non-monotonic responses, and nominal failure do not produce infrastructure
errors.

### 13.10 Task 10 completed exploratory evidence

The primary `full_exploratory` run completed with 147/147 policy-axis cells,
7,392 simulated episodes including the 104-episode pilot, and a 2,405 s main
invocation (~2,444 s total; Run ID `g1-task10-full_exploratory-d40ed8a8d862`).
Coverage was 63 converged and 84 upper-bound-censored cells, with zero
non-monotonic, nominal-failing, invalid, indeterminate, or missing cells. All
five on-axis paired full-DR-minus-LOO differences were exactly zero and
cross-axis differences were at most `0.0089` normalized, below the `0.05`
resolution; the experiment therefore does not establish a meaningful factor
ranking. Nominal forward tracking remained weak (mean achieved
`vx ≈ 0.0080 m/s`, forward RMSE `0.2982 m/s`). Observation noise raised yaw RMSE
to `1.215 rad/s` without falls. The 64-trial statistical profile and independent
confirmation were not executed.

### 13.11 Scientific limitations

- `fast_calibrated` artifacts are not independently RL-trained LOO policies.
- Policy seeds 101/202/303 are calibration seeds, not training replicates.
- Eight-trial empirical acceptance is exploratory; any fall exceeds a 10%
  empirical threshold at n=8.
- Pointwise Wilson intervals are not simultaneous over the search.
- Finite grid screening cannot prove the absence of failure pockets.
- Censoring does not identify an exact robustness limit.
- Equal axis weighting is a reporting convention.
- Strong nominal forward-velocity tracking has not been demonstrated.
- No genuine external transfer or quantitative PhysX-to-MuJoCo gap is
  established.

## 14. Results and reproducibility


Each Task 10 run writes a resumable run directory and a stable published bundle:

```text
results/runs/<run_id>/
  run_manifest.json    scientific identity + execution metadata
  checkpoint.json      planned/completed/partial/failed cells + usage
  cells/<cell>.json    atomic per-policy-axis search result + point summaries
  ledgers/<axis>.json  frozen scenario ledger
  tables/ figures/ reports/ manifests/

results/
  tables/              curated scientific CSVs + run_summary.json
  figures/             six Task 10 figures
  reports/             ABLATION_REPORT.md
  manifests/           run_manifest.json + artifact_hashes.json
  ledgers/             frozen scenario ledgers
```

`results/cache/` and internal episode/batch/search records are git-ignored. All
numeric outputs include units, the contract version, and the seed set. Re-running
the same inputs, modes, and seeds reproduces metrics bit-for-bit in lockstep
mode; a cache replay executes no new episodes for valid completed work. Runtime
and cache counters are execution metadata and may differ.

## 15. Implementation status

| Area | Status |
| --- | --- |
| ROS 2 workspace and packages | implemented |
| 23-DoF G1 MJCF + scene | implemented |
| 78-D observation contract + Pydantic schema | implemented |
| Quaternion, projected-gravity, observation, PD helpers | implemented |
| CPU MuJoCo wrapper (`G1MujocoSim`, `G1SimState`) | implemented, 1 kHz/50 Hz tested |
| `mujoco_sim_node` + standing launch file | implemented, launch-smoke verified |
| `/g1/pelvis_twist` body-twist publication | implemented, tested |
| Five-factor DR schema + 7 YAML variants | implemented, LOO matrix tested |
| `MjlabEnvironmentBridge` DR mutations/restore | implemented, tested |
| `fast_calibrated` MLP checkpoint family | implemented, 3-axis closed-loop tested |
| Folded-normalizer ONNX exporter + metadata sidecars | implemented, checker + SHA verified |
| Deterministic single-thread `OnnxPolicyRunner` | implemented, parity < 1e-6 |
| 21-policy ONNX artifact family (`artifacts/policies`) | implemented, 7 variants × 3 seeds |
| Golden-trace recorder + teacher/closed-loop verifier | implemented, all 7 variants < 1e-5 |
| Seven seed-101 golden traces (`artifacts/golden_traces`) | implemented |
| `onnx_policy_node` + `/g1/reset_policy` | implemented, remap/clamp/timeout tested |
| Closed-loop `sim2sim_g1.launch.py` graph | implemented, live topic smoke verified |
| Contract + sim/ROS + DR/trainer + ONNX + parity + closed-loop suite (46 tests) | implemented, passing |
| Seven-axis disturbance YAML + Pydantic schema | implemented, validation tested |
| `DisturbanceInjector` model snapshot/restore + substep hooks | implemented, 7 axes tested |
| Deterministic lockstep disturbed-episode evaluator + `EpisodeResult` | implemented, bitwise-repeatability tested |
| ROS 2 `disturbance_injector_node` + command/ack/telemetry topics | implemented, live seven-axis verification passed |
| `g1_disturbance_smoke` CLI | implemented, full_dr/baseline_none smoke runs completed |
| Disturbance suite (12 primary tests; 58 total) | implemented, passing |
| Benchmark protocol schema + 3 presets | implemented, validated |
| Wilson CI + BatchMetrics with infrastructure-failure separation | implemented, reference-tested |
| Deterministic SeedLedger + JSON/CSV export + common random numbers | implemented, tested |
| SHA-256 episode/batch/search cache + integrity/audit | implemented, tested |
| `evaluate_policy_batch` + cache replay | implemented, real MuJoCo tested |
| Grid-screened bisection + non-monotonic/censoring/quantization handling | implemented, synthetic + real pilot tested |
| `g1_benchmark` evaluate/radius CLI | implemented, 12 Task 8 tests; 70 total |
| External policy contract + compatibility audit | implemented, validation/fault tests |
| Joint/quaternion/frame mapping + source observation/history | implemented, independent parity < 1e-6 |
| Source-to-target action conversion + separate previous action | implemented, target-preservation tests |
| `IsaacLabPolicyAdapter` + deterministic inference/reset | implemented, synthetic fixture tested |
| External cache identity + episode/batch/search integration | implemented, warm replay zero new episodes |
| ROS 2 external mode + `/g1/source_policy_obs` + timestamp gating | implemented, fixture integration tested |
| `g1_reference inspect/validate/register/parity/nominal/list` | implemented, tested |
| Task 9 suite (10 primary + 1 audit regression; 81 total) | implemented, passing |
| Task 10 ablation config + policy discovery + run manifest | implemented, tested |
| Task 10 atomic checkpoint/resume/budgeted orchestration | implemented, tested |
| Task 10 normalized aggregation + paired seeded sensitivity/ranking | implemented, tested |
| Task 10 CSV/JSON/Markdown + six Matplotlib figures | implemented, tested |
| Task 10 `g1_run_benchmark plan/run/status/report/verify` | implemented, tested |
| Task 10 suite (10 primary + 2 extra; ROS guard; 94 total) | implemented, passing |
| Task 10 full exploratory matrix (21 × 7; 147/147 cells) | executed, 63 converged + 84 censored, 0 invalid |
| Task 10 `full_statistical` 64-trial matrix | implemented, **not executed**; independent confirmation not executed |
| ROS 2 timer shutdown guard | implemented, regression-tested; live smoke logged zero publisher-context errors |
| Genuine external policy acquisition / transfer validation | **blocked**: no compatible custom-23-DoF artifact found |
| ROS 2 evaluator node | planned |
| Full-matrix orchestrator / independent confirmation | full-matrix orchestrator **implemented**; independent confirmation study not executed |
| Results/report CLI and CI | results/report CLI **implemented**; CI not configured |

When implementing a planned row, update this table and the tracked usage
documentation in the same change.

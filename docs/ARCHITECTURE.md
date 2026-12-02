# Architecture — G1 Sim2Sim Robustness Benchmark

Status: living design, bootstrap revision 0.7 (2026-12-02).

This document is the design source of truth for the benchmark. `CLAUDE.md`
contains the day-to-day commands and conventions; this file defines the system
boundaries and contracts that those commands exercise.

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
  launch/sim_g1_stand.launch.py     standing simulation launch (implemented)
  launch/sim2sim_g1.launch.py       closed-loop sim + policy launch (implemented)
  g1_sim2sim/policy/                ONNX session + metadata loading (planned)
  g1_sim2sim/execution/             full benchmark runner + scenarios (planned)
  g1_sim2sim/robustness/            seed ledger, statistics, bisection (planned)
  g1_sim2sim/adapters/isaaclab/     metadata/parity adapter (planned)
  g1_sim2sim/results/               metrics + report writers (planned)

tests/                              contract, sim/ROS, DR/trainer, ONNX, parity, closed-loop, disturbance suites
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
- `ros_nodes/` adapts `execution/`/`disturbances/` primitives to DDS
  types/diagnostics.
- `robustness/` consumes the lockstep `EpisodeResult`/`BenchmarkRunner`
  interface, never a concrete ROS node.
- `adapters/isaaclab/` is optional; importing the package must not require
  Isaac Lab to be installed.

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
  (`run_disturbed_episode`) and the `g1_disturbance_smoke` CLI. The full
  benchmark/statistics runner and the `python -m g1_sim2sim.execution.lockstep`
  command remain planned for Task 8.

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
| `/g1/policy_obs` | `std_msgs/msg/Float64MultiArray` | policy → eval | 50 Hz | exactly 78 values, introspected policy input |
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
| `/g1/reset_policy` | `std_srvs/srv/Trigger` | eval → policy | zero `prev_action`, clear cached joint/IMU/stamp state, reset the observation-noise RNG/configuration, publish reset acknowledgement |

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
applied. The ROS graph is integration validation; published robustness scores
are produced only by Fast Lockstep Mode.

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
```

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
`/g1/reset_sim` then `/g1/reset_policy`; this is documented in `CLAUDE.md`.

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

## 11. Robustness radius engine

### Definitions

Task 7's axes use physical severities `s_i` (kg, m/s, ms, etc.), not a
normalized `λ`. For policy π and axis i, let `p_i(s)` be the episode success
rate under physical severity `s`, estimated with the same fixed episode seed
suite. Let `p_min` be the required success probability (default 0.90). The
robustness radius is

```text
r_i = max { s ∈ [0, s_max,i] : p_i(s) ≥ p_min }
```

Each axis returns a lower-bound radius (`lo`), so reported values are
conservative. `s_max,i` is the finite upper bound from `axes_7.yaml`; a policy
still passing there is reported as `≥ s_max,i`, not as infinite. A generic
normalized tolerance is not meaningful across units, so Task 8 should use a
per-axis tolerance such as 2% of `s_max,i`.

### Success criterion

An episode succeeds only if all of the following hold over the evaluation
horizon (default 10 s = 500 control steps):

1. No fall: pelvis height stays above 0.35 m, and roll/pitch stay below 0.8 rad
   after the 0.5 s settling window.
2. No invalid contact or simulation divergence (NaN, non-finite state).
3. Tracking: for commanded velocity scenarios, the final 80% of the episode has
   mean absolute error ≤ 0.25 m/s (vx, vy) and ≤ 0.30 rad/s (yaw). For the stand
   scenario, planar drift ≤ 0.30 m.
4. No command timeout or missing policy output in ROS Graph Mode.

The exact thresholds live in scenario metadata and are written to results;
changing them changes the meaning of a radius.

### Bisection algorithm

```text
evaluate(policy, axis, s, seeds) -> success_rate

if evaluate(0) < p_min:
    return UNSTABLE_AT_NOMINAL       # configuration bug; do not report a radius

if evaluate(s_max) >= p_min:
    return s_max                     # lower bound at domain limit

lo, hi = 0.0, s_max
while (hi - lo) > tol and iterations < max_iterations:
    mid = 0.5 * (lo + hi)
    if evaluate(mid) >= p_min:
        lo = mid
    else:
        hi = mid

return lo                            # conservative lower bound
```

Implementation requirements:

- Common random numbers: same seed set at every physical severity and across
  policies, so differences reflect severity rather than noise.
- Deterministic policy inference and simulator settings; isolated worker
  processes; no ROS.
- `N` episodes per evaluation (default 64), `p_min = 0.90`,
  `tol = 0.02 · s_max,i`, `max_iterations = 10`; report Wilson intervals.
- A monotonicity check is recorded for each axis. If the success curve is
  non-monotone, results are marked and the conservative lower bracket is used.
- Evaluate in lockstep mode only. ROS Graph Mode runs the same scenarios for
  integration but is excluded from radius scores.
- Scenarios: stand, forward 1.0 m/s, lateral 0.5 m/s, yaw 0.5 rad/s, and a
  mixed command; the radius vector is reported per axis and per scenario.
- One axis is active per episode; combined-axis interactions are a later
  extension.

### Reporting

For each policy, report:

- the 7-vector of per-axis radii in each axis's physical unit (kg, m/s, ms, ...);
- minimum radius, geometric mean of positive radii, and nominal success rate;
- scenario breakdown and confidence intervals;
- failures with seed, time, state, and active axis value.

Because the axes have different units, a minimum or geometric mean across the
raw physical radii is only a coarse summary. Report the per-axis vector as the
primary result. No single scalar replaces it; a leaderboard may show a
normalized-per-axis minimum/geometric mean alongside the physical vector.

## 12. Isaac Lab cross-engine adapter

Purpose: take an Isaac Lab / mjlab-trained policy artifact and evaluate it in the
MuJoCo benchmark without silently changing its observation, action, or joint
semantics.

### Inputs

- ONNX policy (or a policy adapter that produces the same 23-D action).
- `PolicyMetadataSidecar` JSON: policy name, `obs_dim`, joint names/order,
  action scale, control rate, source, notes.
- Optional training metadata: observation scales, PD gains, default pose, URDF/
  USD asset hashes.

### Validation pipeline

1. Load the sidecar and validate against the contract:
   `sidecar.validate_against(contract)`.
2. Validate the ONNX input shape `(1, 78)` (or documented batch shape) and output
   shape `(1, 23)`; reject dynamic shapes that cannot be fixed to one sample.
3. Remap policy joint order to canonical order **by name**, never by positional
   assumption. Reject missing, duplicate, or extra joints.
4. Check action scale, control rate, and observation scales. A policy trained
   with a different scale is not silently accepted; an explicit conversion
   profile is required and recorded.
5. Check the Isaac Lab asset against the MJCF: joint names/axes/limits, default
   pose, link masses/inertias, foot geometry, floor friction. Tolerances are
   reported as warnings or hard failures per field.

### Parity harness

```text
MuJoCo state trace ──► observation adapter ──► policy ──► action
        │                                            │
        └────────────── torque/PD parity ◄───────────┘
                        │
                rollout divergence report
```

- Replay a deterministic MuJoCo state/action trace through the Isaac Lab
  observation functions and compare each of the six observation terms separately.
- Compare actions for identical observations, then compare contract PD torque and
  MuJoCo actuator torque.
- Run short rollouts from identical initial states and report divergence in base
  pose, joint positions, and applied torque.
- Keep cross-engine differences explicit (contact solver, integrator, actuator
  model, asset geometry). They are the sim2sim gap, not something to mask with
  tolerance inflation.

The adapter is optional and lazily imported; the core package must install and
test without Isaac Lab.

## 13. Results and reproducibility

Each run writes:

```text
results/<run_id>/
  metadata.json        git SHA, contract/MJCF/ONNX hashes, versions, seeds
  config.yaml          scenario, policy, axes, thresholds
  episodes.jsonl       per-episode success, radius bracket, failure reason
  metrics.json         per-axis radii, confidence intervals, aggregates
  report.md            human-readable summary
```

`results/cache/` is git-ignored. All numeric outputs must include units, the
contract version, and the seed set. Re-running the same inputs, modes, and seeds
must reproduce metrics bit-for-bit in lockstep mode (or document the exact
divergence source if the platform cannot guarantee it).

## 14. Implementation status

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
| Fast Lockstep benchmark/statistics CLI | planned |
| ROS 2 evaluator node | planned |
| Seed ledger, statistical metrics, result cache | planned |
| Bisection radius engine (physical severity, section 11) | planned |
| Isaac Lab adapter / parity harness | planned |
| Results/report CLI and CI | planned |

When implementing a planned row, update this table and `CLAUDE.md` in the same
change.

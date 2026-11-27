# CLAUDE.md — G1 Sim2Sim Robustness Benchmark

This file is the working guide for contributors and coding agents. It is a living
document: update it whenever commands, conventions, or implementation status
change. Design changes belong in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
first, then in code and tests.

## Project

A sim-to-sim robustness benchmark for 23-DoF Unitree G1 humanoid locomotion
policies. The project compares policies trained in Isaac Lab / mjlab against a
standalone MuJoCo runtime, exposes a ROS 2 Jazzy graph for integration, exports
policies to ONNX with validated metadata, and measures robustness along seven
evaluation disturbance axes using five-factor LOO domain-randomization policies.

Target platform:

- Ubuntu 24.04
- ROS 2 Jazzy
- Python 3.12
- MuJoCo, ONNX Runtime, NumPy, Pydantic v2, PyTorch

Remote: <https://github.com/KuNaL8103/G1-sim2sim_benchmark>

## Repository layout

```text
.
├── CLAUDE.md                      # working guide + current status (this file)
├── docs/ARCHITECTURE.md           # system source of truth
├── src/
│   ├── g1_description/            # ament_cmake; MuJoCo MJCF only
│   │   ├── CMakeLists.txt
│   │   ├── package.xml
│   │   └── mjcf/
│   │       ├── g1_23dof.xml
│   │       └── scene.xml
│   └── g1_sim2sim/                # ament_python; benchmark core
│       ├── configs/contract/g1_23dof_contract.yaml
│       ├── configs/dr/*.yaml      # 7 five-factor DR variants
│       ├── g1_sim2sim/contract/schema.py
│       ├── g1_sim2sim/sim/mujoco_env.py
│       ├── g1_sim2sim/ros_nodes/mujoco_sim_node.py
│       ├── g1_sim2sim/train/dr_config.py
│       ├── g1_sim2sim/train/mjlab_wrapper.py
│       ├── g1_sim2sim/export/onnx_exporter.py
│       ├── g1_sim2sim/inference/onnx_runner.py
│       ├── g1_sim2sim/parity/golden_trace.py
│       ├── launch/sim_g1_stand.launch.py
│       ├── package.xml
│       ├── setup.cfg
│       └── setup.py
├── tests/
│   ├── test_01_contract.py
│   ├── test_02_mujoco_sim.py
│   ├── test_03_dr_and_trainer.py
│   ├── test_04_onnx_export_runner.py
│   └── test_05_golden_trace_parity.py
├── artifacts/policies/            # exported .onnx + .onnx.meta.json family
├── artifacts/golden_traces/       # seven seed-101 .npz traces + JSON summaries
└── results/                       # generated benchmark outputs; cache ignored
```

## Build and test commands

Always source the ROS 2 distribution before building:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
pytest tests/test_01_contract.py tests/test_02_mujoco_sim.py tests/test_03_dr_and_trainer.py tests/test_04_onnx_export_runner.py tests/test_05_golden_trace_parity.py -v
```

One-liner from a clean shell:

```bash
source /opt/ros/jazzy/setup.bash && \
colcon build --symlink-install && \
source install/setup.bash && \
pytest tests/test_01_contract.py tests/test_02_mujoco_sim.py tests/test_03_dr_and_trainer.py tests/test_04_onnx_export_runner.py tests/test_05_golden_trace_parity.py -v
```

Useful variants:

```bash
# Rebuild a single package
colcon build --symlink-install --packages-select g1_sim2sim

# Run the whole test suite
pytest -q

# Export all 7 variants x 3 seeds to artifacts/policies
ros2 run g1_sim2sim g1_export_policies

# Record all 7 seed-101 golden traces and verify Sim2Sim parity
ros2 run g1_sim2sim g1_verify_parity

# Launch the standing simulation and inspect it
ros2 launch g1_sim2sim sim_g1_stand.launch.py
ros2 topic echo /g1/joint_states --once
ros2 service call /g1/reset_sim std_srvs/srv/Trigger {}

# Confirm MuJoCo compiles the installed scene
python3 -c "import mujoco; mujoco.MjModel.from_xml_path('install/g1_description/share/g1_description/mjcf/scene.xml')"
```

Python dependencies (`numpy`, `mujoco`, `pydantic>=2`, `PyYAML`, `pytest`, `torch`,
`onnx`, `onnxruntime`) are not installed by `colcon`. On PEP 668 systems, prefer a
virtual environment with `--system-site-packages` so ROS 2 Python packages remain
visible:

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install mujoco "pydantic>=2" PyYAML pytest torch "onnx==1.17.0" onnxruntime
```

If `pip` insists on PEP 668, the current user-site fallback is
`python3 -m pip install --user --break-system-packages ...`; this writes to
`~/.local` and does not modify `/usr`. Do not modify the system Python to work
around packaging errors.

This machine has PyTorch 2.6 and ONNX Runtime 1.31. `onnx` is pinned to 1.17.0
because newer releases pull NumPy 2.x, which conflicts with the installed
SciPy 1.12 / NumPy 1.26 environment.

## Coding conventions

- Python 3.12, type hints on public functions, Pydantic v2 models, NumPy arrays.
- The YAML contract is the single source of truth for joint order, gains,
  default pose, observation scales, and timing. Do not duplicate those constants
  in runtime code or tests.
- Any change to canonical joint order, observation layout, gains, action scale,
  or timing is a contract change: bump `schema_version`, update
  `docs/ARCHITECTURE.md`, add a migration note, and update tests.
- Policy inputs/outputs are `float32`; internal math may use `float64` and is
  cast once at the observation boundary. Observations must be finite and have
  shape `(78,)`.
- Fail closed: reject non-finite state/action, wrong vector lengths, unknown
  joints, and policy sidecars whose joint order or `obs_dim` does not match the
  contract.
- Core simulation, observation, PD, and robustness code must not depend on ROS
  message types or wall-clock time. Adapters at the edge may.
- Keep runs reproducible: explicit seeds, process-based parallelism, no
  unseeded randomness in scoring, and no wall-clock values in benchmark metrics.
- Do not edit generated `build/`, `install/`, or `log/` artifacts. Never commit
  them.

## Coordinate and quaternion conventions

- MuJoCo world/body frame: `x` forward, `y` left, `z` up, right-handed, metres,
  radians, seconds. This matches ROS 2 REP-103 body conventions.
- The G1 base body is `pelvis`; the IMU site is `imu`, coincident with the pelvis
  origin. The free joint places the pelvis at `z = 0.78 m` in the home keyframe.
- Quaternions in MuJoCo, NumPy, the contract, and all Python APIs are
  `[w, x, y, z]`. Normalize before use.
- ROS 2 `sensor_msgs/msg/Imu` splits the scalar and vector fields. Map explicitly;
  never rely on array-like field order:

  ```python
  quat_wxyz = np.array([
      msg.orientation.w,
      msg.orientation.x,
      msg.orientation.y,
      msg.orientation.z,
  ])
  gyro_body = np.array([msg.angular_velocity.x,
                        msg.angular_velocity.y,
                        msg.angular_velocity.z])
  accel_body = np.array([msg.linear_acceleration.x,
                         msg.linear_acceleration.y,
                         msg.linear_acceleration.z])
  ```

  Publishing is the inverse mapping. Reject a zero-norm orientation.
- Projected gravity is `R(q_body_to_world).T @ [0, 0, -1]`. With the right-handed
  x-forward/y-left/z-up frame, a positive rotation about `+Y` is nose-down;
  the contract test's `+90°` nose-up pitch is a rotation about `-Y` and yields
  `[-1, 0, 0]`.
- Canonical joint order is 23 entries: left leg (6), right leg (6), waist (3),
  left arm (4), right arm (4). The order in
  `configs/contract/g1_23dof_contract.yaml` is the only valid order for MJCF
  actuators, observations, ROS `JointState`, ONNX tensors, and sidecars.
- `cmd_vel` is `[linear.x, linear.y, angular.z]` from `geometry_msgs/Twist`.
  Other Twist fields are ignored (or rejected by strict adapters).

## Timing and determinism

- Physics: `dt = 0.001 s` (1000 Hz), `decimation = 20`, policy/control:
  `50 Hz`. The contract validator enforces `physics_dt * decimation == 1 / control_hz`.
- Policy inference happens once per 20 physics steps. The raw 23-D action is
  held for those 20 substeps. The PD torque is re-evaluated at every 1 kHz
  physics step from the held action and current `q, dq`, then clipped.
- Fast Lockstep Python Mode is the authoritative benchmark: no ROS middleware,
  simulation time advances only by fixed steps, and runs are isolated in
  separate processes when parallelized.
- ROS 2 Jazzy Graph Mode is for integration and message-contract validation. It
  is not bit-exact with lockstep and must never be used for published scoring.
- ONNX Runtime must be configured for deterministic single-threaded CPU
  execution:

  ```python
  import onnxruntime as ort

  options = ort.SessionOptions()
  options.intra_op_num_threads = 1
  options.inter_op_num_threads = 1
  options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
  options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
  options.use_deterministic_compute = True
  options.add_session_config_entry("session.intra_op.allow_spinning", "0")

  session = ort.InferenceSession(
      policy_path,
      sess_options=options,
      providers=["CPUExecutionProvider"],
  )
  ```

  Also set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, and
  `MKL_NUM_THREADS=1` in benchmark processes.

## PD actuation

For every joint in canonical order:

```text
q_target = q_default + action_scale * action          # action_scale = 0.25
tau      = Kp * (q_target - q) - Kd * dq
tau      = clip(tau, -tau_limit, +tau_limit)
```

`q_default`, `kp`, `kd`, and `tau_limit` come from the contract. MuJoCo motors
are torque actuators with matching `ctrlrange`; the simulator writes the clipped
torque to `data.ctrl` on every physics step. Do not implement a second PD law in
the ROS bridge or ONNX runner.

## Testing rules

- `tests/test_01_contract.py` is the contract gate. It validates the 23-joint
  78-D contract, MJCF compilation and naming, quaternion/gravity conventions,
  deterministic observation assembly, sidecar round-trip + rejection, and PD
  torque clipping.
- `tests/test_02_mujoco_sim.py` covers the CPU MuJoCo wrapper and ROS 2 node:
  reset/stand stability, decimation timing, bitwise determinism, fall detection,
  torque saturation, topic publication, command intake, and the reset service.
- `tests/test_03_dr_and_trainer.py` covers the seven DR configs, five-factor LOO
  matrix, bridge mutation/restore behavior, MLP forward pass, checkpoint
  generation/determinism, three-axis closed-loop command response, and schema
  validation.
- `tests/test_04_onnx_export_runner.py` covers ONNX export/checker, folded
  nontrivial normalization, PyTorch↔ONNX parity, bitwise runtime determinism,
  SHA/sidecar tamper rejection, contract-mismatch rejection, inference latency,
  and the 21-artifact family plus an ONNX closed-loop rollout.
- `tests/test_05_golden_trace_parity.py` covers trace file completeness,
  teacher-forced observation/action parity, 100-step closed-loop rollout parity,
  joint-order/quaternion/decimation fault detection, and family-wide parity for
  all seven seed-101 variants.
- Add tests with each feature. Keep tests deterministic and independent of wall
  clock; prefer golden traces and fixed seeds.
- If `pytest` cannot find `g1_sim2sim`, the workspace was not sourced; run
  `source install/setup.bash` rather than adding ad-hoc `sys.path` entries.

## Current status

Last updated: 2026-11-27.

Implemented:

- Git repository on `main`, `origin` set to the GitHub remote, ROS 2 Jazzy
  `colcon` workspace with `g1_description` (ament_cmake) and `g1_sim2sim`
  (ament_python).
- Self-contained 23-DoF G1 MJCF (`mjcf/g1_23dof.xml`, `mjcf/scene.xml`) with a
  floating pelvis at 0.78 m, 35.0 kg total mass, canonical joint order, 23
  torque actuators, pelvis IMU sensors (`framequat`, `gyro`, `accelerometer`,
  `framelinvel`), and a `home` keyframe. The default pose is a straight-leg
  stance (`q_default = 0`) with flat soles; ankle-pitch gains are `Kp=300`,
  `Kd=6` so the passive zero-action hold is stable.
- Versioned 78-D observation contract YAML, Pydantic v2 schema (`G1Contract`,
  `JointContractSpec`, `ObservationLayoutSpec`, `PolicyMetadataSidecar`),
  quaternion/projected-gravity/observation assembly utilities, and clipped PD
  torque calculation.
- `G1MujocoSim` / `G1SimState` in `sim/mujoco_env.py`: headless CPU MuJoCo,
  1 kHz physics / 50 Hz policy decimation, contract PD torque at every physics
  substep, IMU/body-frame state, 78-D observation assembly, deterministic reset,
  fall detection, and per-substep torque-peak diagnostics.
- `mujoco_sim_node` in `ros_nodes/mujoco_sim_node.py`: publishes
  `/g1/joint_states`, `/g1/imu`, `/g1/is_fallen`; subscribes `/g1/joint_cmd`;
  provides `/g1/reset_sim`; parameters `control_rate_hz=50.0` and
  `enable_timer=True`.
- `sim_g1_stand.launch.py` installed under the package share and verified to
  start cleanly, publish all three topics, hold the stand, and handle SIGINT.
- Five-factor DR schema (`DRFactorSpec` base + factor specs, `DRVariantConfig`)
  with seven YAML configs: `baseline_none`, `full_dr`, and five `loo_no_*`
  variants. The package share installs `configs/dr/*.yaml`.
- `MjlabEnvironmentBridge`: restores nominal MJCF/model values on reset,
  applies friction, torso mass/CoM, PD gain/torque, scheduled pelvis xy push
  impulses, and seeded observation noise only for enabled factors. Optional
  `mjlab` discovery/adapter hook; deterministic CPU `G1MujocoSim` default.
- `RunningMeanStdNormalizer`, `G1ActorMLP`, and the `fast_calibrated`
  `train_or_generate_family` checkpoint generator. Checkpoints include actor and
  normalizer state dicts, variant/seed metadata, DR config, and contract hash.
  `full_dr_seed101.pt` tracks forward, lateral, and yaw commands in closed loop
  without falling.
- `PolicyMetadataSidecar` expanded with ONNX fields: `policy_id`,
  `variant_name`, `seed`, `onnx_sha256`, `engine_origin`, `action_dim`,
  canonical `q_default`/`kp`/`kd`/`tau_limit`, `physics_dt`, `decimation`, and
  an exact `obs_layout` (offsets, dims, scales).
- `export/onnx_exporter.py`: `FoldedPolicyModule`, opset-17 TorchScript export
  with dynamic batch, ONNX checker, SHA-256 sidecars, and
  `export_policy_family`. The console script
  `ros2 run g1_sim2sim g1_export_policies` generated all 7 variants × 3 seeds
  under `artifacts/policies/` (21 `.onnx` + 21 `.onnx.meta.json`).
- `inference/onnx_runner.py`: deterministic single-thread CPU `OnnxPolicyRunner`
  with sidecar/contract validation, SHA-256 tamper detection, 1-D/batched
  prediction, and ONNX/PyTorch parity better than `1e-6`.
- `parity/golden_trace.py`: records deterministic PyTorch traces on nominal
  `baseline_none` physics with the full 78-D contract, runs teacher-forced and
  pure 100-step closed-loop verification against `G1MujocoSim` +
  `OnnxPolicyRunner`, supports fault-injection hooks, and writes compressed
  traces plus SHA-256/contract JSON summaries.
- `ros2 run g1_sim2sim g1_verify_parity` generated all seven seed-101 traces in
  `artifacts/golden_traces/` and reports PASS for every variant. Teacher
  observation error is 0; teacher action error is ≈`1.2e-6`; closed-loop
  observation/action error is ≤`2.2e-6` at `atol=1e-5`.
- Tests: `test_01_contract.py` + `test_02_mujoco_sim.py` +
  `test_03_dr_and_trainer.py` + `test_04_onnx_export_runner.py` +
  `test_05_golden_trace_parity.py` = 38/38 passing after
  `colcon build --symlink-install`, `source install/setup.bash`, and `pytest`.
  The zero-action hold also passed a 60 s manual stability check.

Not yet implemented (planned; see `docs/ARCHITECTURE.md`):

- Fast Lockstep runner CLI wired to the ONNX policy family.
- ROS 2 policy, disturbance, and evaluator nodes; benchmark launch graph.
- Seven-axis evaluation disturbance sampler and bisection radius engine.
- Results/report generation, CI, packaging, and benchmark CLI.
- Isaac Lab cross-engine adapter and parity harness.

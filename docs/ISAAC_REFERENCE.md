# Isaac Lab / external reference policy audit (Task 9)

Status: adapter infrastructure implemented; genuine external-policy validation
blocked by target-model incompatibility. No genuine external policy has been
executed in the benchmark. Synthetic fixtures exercise the pipeline only.

This document records the provenance, compatibility, and evidence status of
externally sourced Unitree G1 policies. It is deliberately separate from
`docs/ARCHITECTURE.md` (system design) and `docs/BENCHMARK.md` (usage).

## 1. Evidence taxonomy

A successful adapter test is not proof that a trained external policy transferred.
The project distinguishes six evidence levels:

| Level | Meaning | Current status |
| --- | --- | --- |
| 1 | Synthetic adapter fixture | **verified** in `tests/test_09_isaac_lab_adapter.py` |
| 2 | Externally sourced policy with documented provenance | **candidates audited**, no compatible artifact acquired |
| 3 | Verified Isaac Lab PhysX-trained policy | **not established** for any candidate (no upstream checkpoint hash chain or training log) |
| 4 | Successfully executed target MuJoCo policy transfer | **blocked** by morphology incompatibility |
| 5 | Nominally qualified locomotion policy | **not evaluated** for a genuine reference |
| 6 | Quantified cross-engine degradation with matched source/target measurements | **not available**; no source-engine trace or metrics |

Do not upgrade a lower level to a higher one because an ONNX file loads, a policy
survives, or a robot moves forward.

## 2. Candidate audit

The exact repository revisions below were inspected on 2026-12-02. Hashes are
SHA-256 of the artifact bytes downloaded from the recorded revision. Unknown or
unpublished values are recorded as `not_published`, `not_available`, or left
`null`; they are not invented.

| Candidate | Source revision | Artifact | SHA-256 | Framework / backend | Morphology | Status |
| --- | --- | --- | --- | --- | --- | --- |
| `unitree_rl_lab_g1_23dof_velocity_v0` | `f6937d0c8276d5070d9f93da2be0cfa6d2929d87` (policy added in `92c23df80fe9`) | `deploy/robots/g1_23dof/config/policy/velocity/v0/exported/policy.onnx` | `4a6789ac4742c8ae3467422f3f6c9a0bb9e19be6f2a425c65a98e27f6ba8ccc3` | Isaac Lab / PhysX | Unitree 23-DoF rev 1.0: waist yaw + wrist roll | `requires_robot_model_change` |
| `unitree_rl_lab_g1_29dof_velocity_v0` | `4960b84732b0c2ec593dccbfe963fda1bcd7b1e3` | `deploy/robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx` | `610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f` | Isaac Lab / PhysX | Unitree 29-DoF rev 1.0 | `requires_robot_model_change` |
| `unitree_rl_gym_g1_12dof` | `276801e46c5d433564f24658bac64f254b7d2d4b` | `deploy/pre_train/g1/motion.pt` | `cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d` | Isaac Gym / PhysX | 12-DoF legs-only G1, fixed waist/arms | `requires_robot_model_change` |
| `unitree_rl_mjlab_g1_23dof_velocity` | `f954f6e28d214153a340e43e475853cbcc16df88` | policy slot empty | `null` | mjlab / MuJoCo Warp | Unitree 23-DoF rev 1.0 | `artifact_unavailable` |
| `isaac_lab_official_g1_velocity` | `467b34575a08c73e5da40b9e61f3c3a202221916` | no committed checkpoint | `null` | Isaac Lab / PhysX | Unitree 29-DoF | `artifact_unavailable` |
| `apex_humanoid_g1` | `e606ff7186099e824a62d906688e48173a5ca66e` | no committed checkpoint | `null` | Isaac Lab / PhysX | research G1 variant | `artifact_unavailable` |
| `gaitkeeper` | `a0111a4bc91cc9694124617f89c9d018eaf84bdf` | no policy weights | `null` | analysis tool | n/a | `artifact_unavailable` |

Machine-readable entries, including rejection reasons and source config hashes,
are in
[`src/g1_sim2sim/configs/isaac_adapter/reference_registry.yaml`](../src/g1_sim2sim/configs/isaac_adapter/reference_registry.yaml).

### 2.1 Strongest 23-DoF candidate

`unitree_rl_lab_g1_23dof_velocity_v0` is the strongest genuine external candidate:

- 23 actions, position-target semantics, 50 Hz control, 0.25 per-joint action scale.
- 390-D input: five-frame history of `base_ang_vel` (scale 0.2),
  `projected_gravity` (1.0), `velocity_command` (1.0), `joint_pos_rel` (1.0),
  `joint_vel_rel` (0.05), `last_action` (1.0). History is term-major, oldest to
  newest, initialization by repeating the first frame.
- Default pose: hip pitch -0.1, knee 0.3, ankle pitch -0.2, shoulder pitch 0.3,
  shoulder rolls ±0.25, elbows 0.97, wrist rolls ±0.15.
- Gains: hips 100/2, knees 150/4, ankles 40/2, waist yaw 200/5, arms/wrists 40/1.
- License: Apache-2.0 (upstream `unitree_rl_lab`). Weights are not redistributed
  by this repository.

The candidate is rejected because the benchmark target is a different 23-DoF
model:

| Source joint family | Target joint family |
| --- | --- |
| 12 legs | 12 legs (shared) |
| `waist_yaw_joint` | `waist_yaw_joint` (shared) |
| 10 arm joints including `left/right_wrist_roll_joint` | 8 arm joints including shoulder p/r/y and elbow, no wrists |
| no `waist_roll_joint` / `waist_pitch_joint` | `waist_roll_joint` / `waist_pitch_joint` present |

Only 21 of 23 joints share names. Mapping the two wrist actions onto the two
waist joints would be a fabricated semantics change; truncating or zero-padding
would also be invalid. The source PD gains also differ materially (waist yaw 200
vs target 100; ankle pitch/roll 40 vs target 300/40). This is a
`requires_robot_model_change` verdict, not a policy-quality judgement.

### 2.2 29-DoF and 12-DoF candidates

The official 29-DoF policy expects a 480-D five-frame input and outputs 29 joint
targets. Six actions cannot be truncated and the missing observation semantics
cannot be zero-padded.

The Unitree 12-DoF Isaac Gym policy outputs 12 leg actions and expects a 47-D
input with a gait phase. Its source robot is a legs-only morphology; the target
has actuated waist and arms, so holding those joints would be target behavior not
defined by the source deployment contract. The artifact is also a TorchScript
LSTM with internal hidden/cell state (`policy_lstm_1`, 64 hidden units), which
this adapter explicitly does not support.

## 3. Training-backend evidence

| Candidate | Backend claim | Evidence | Verdict |
| --- | --- | --- | --- |
| chenlockyer 23-DoF | PhysX via Isaac Lab | Training config imports `isaaclab`; deploy YAML and ONNX committed in the same repository; no training log/checkpoint hash chain | documented external provenance, not independently verified |
| unitree_rl_lab 29-DoF | PhysX via Isaac Lab | Official Unitree Isaac Lab repository; matching env/deploy config | documented external provenance |
| unitree_rl_gym 12-DoF | PhysX via Isaac Gym | Isaac Gym training config and pretrained TorchScript | documented external provenance |
| unitree_rl_mjlab | MuJoCo Warp | mjlab training task and MJCF | not PhysX |

Isaac Lab is a framework, not proof of the PhysX backend. The adapter records
`training_backend` explicitly and never labels a policy `isaac_lab_physx` merely
because its repository mentions Isaac Lab. A synthetic fixture is forced to
`policy_provenance: synthetic_adapter_fixture`, `training_framework: synthetic`,
and `training_backend: none`; the normal fixture builder cannot produce PhysX
provenance.

## 4. Adapter contract and source/target boundary

The external contract is independent of the native
`PolicyMetadataSidecar` and `G1Contract`. It records:

- identity: `policy_id`, source, provenance level, training framework/version,
  backend, task, seed, source revision, ONNX and source-artifact hashes, license;
- robot: source/target model ids, source joint roster, explicit target mapping,
  action and observation joint subsets, aliases, signs, position offsets, source
  default pose, gains, torque/position/velocity limits, per-joint action scale,
  and uncontrolled-target behavior;
- observations: ordered terms with frame, units, scale, offset, clipping,
  normalization, history length/layout/initialization, and quaternion convention;
- inference: ONNX names/shapes/dtypes, normalization embedding, feed-forward vs
  history vs recurrent architecture, control rate, quaternion convention, and an
  optional fixed target-to-source body-frame transform;
- action semantics: position-target, velocity-target, or torque (only
  position-target is executable);
- actuator translation: strict or explicit `report_difference`.

Supported source observation terms are `base_lin_vel`, `base_ang_vel`,
`projected_gravity`, `velocity_command`, `joint_pos_rel`, `joint_vel_rel`,
`prev_action`, `quaternion`, and `gait_phase`. Missing raw state is a hard error,
never zeros. Recurrent hidden state, depth/height maps, terrain, privileged
critic inputs, and combined-axis state are not fabricated.

The schema example is
[`src/g1_sim2sim/configs/isaac_adapter/schema_example.yaml`](../src/g1_sim2sim/configs/isaac_adapter/schema_example.yaml).
It is explicitly synthetic and is not a trained policy.

## 5. Joint, quaternion, and action mapping

- Joint mapping is by validated name, with optional aliases, signs, and position
  offsets. A full mapping must be bijective. A target-side subset is allowed only
  when uncontrolled target joints are explicitly held at the target default.
- Quaternions are converted component-wise between `wxyz` and `xyzw`. Projected
  gravity is computed from the normalized quaternion. Sign equivalence `q ≡ -q`
  is tested. A fixed frame transform is a real rotation matrix plus a consistent
  quaternion; component reordering alone is never treated as a frame change.
- Action conversion reconstructs the native desired position first:

  ```text
  q_des_source = q_default_source + action_scale_source * action_source
  q_des_target = sign * q_des_source + position_offset
  action_target = (q_des_target - q_default_target) / action_scale_target
  ```

  The source-native previous action is tracked separately and is never replaced
  by the converted target action, the delayed action, or applied torque.
- Control rate must equal the target 50 Hz. Direct torque or velocity actions are
  rejected. Material gain/torque-limit differences are rejected in `strict` mode
  and explicitly reported in `report_difference` mode; the target PD law still
  runs, so such results are not a bitwise reproduction of source deployment.

## 6. Parity evidence

The adapter test suite verifies:

- Level A: exact joint permutation round-trip, exact `wxyz`/`xyzw` component
  recovery, sign-equivalent gravity, frame-rotation consistency, observation
  scaling/clipping, action target preservation, and term-major history ordering.
- Level B: adapter source observations against an independent implementation
  using only the contract YAML and raw deterministic state, within `1e-6`.
- Level C: adapter source-native ONNX output against an independent matrix
  computation on the same source input, within `1e-6`.
- Fault detection: joint permutation, angular-velocity scaling, default-pose
  offset, action scale, quaternion convention, and history-order faults each
  produce measurable discrepancies.
- Level D: **unavailable**. No genuine source-engine trace is published for the
  candidates, and no trace was fabricated.

Synthetic fixture results are not genuine transfer evidence. The genuine 23-DoF
candidate cannot be instantiated because its contract is
`requires_robot_model_change`; `g1_reference validate` exits nonzero with the
joint-family reasons.

## 7. Genuine nominal qualification and disturbance pilots

**Not executed.** There is no compatible genuine artifact. No nominal velocity
tracking, seven-axis sweep, or robustness-radius search was run with a real
external policy. Reporting synthetic-fixture survival as locomotion would violate
the evidence taxonomy.

A fixture-based live ROS 2 check was run separately: `policy_kind:=external` with
the synthetic 87-D fixture published `/g1/source_policy_obs` (87 values),
kept `/g1/policy_obs` at 78 values, published a 23-D `/g1/joint_cmd`, applied a
friction disturbance, survived `/g1/reset_sim` + `/g1/reset_policy`, resumed
inference after the timestamp rewind, and shut down without stale processes.
This verifies the ROS integration path only; it is not genuine policy transfer.

When a compatible artifact becomes available, the predeclared nominal protocol
should include zero, `0.3 m/s`, `0.5 m/s` (if supported), lateral, and yaw
commands, four-second smoke episodes followed by ten-second episodes. Tracking
thresholds must be selected before observing results. The provisional exploratory
thresholds in the Task 9 brief are `vx RMSE ≤ 0.15 m/s`, `vy RMSE ≤ 0.10 m/s`,
`wz RMSE ≤ 0.25 rad/s`; they are engineering thresholds, not a robotics standard.

## 8. Source-engine evidence and cross-engine comparison

No upstream PhysX evaluation metrics, reference traces, initial states, command
schedules, or episode horizons were published with the candidates. Therefore:

- Category 3 (matched source/target transfer) is not established.
- Category 4 (quantitative engine-specific robustness gap) is not established.
- The target MuJoCo model was not used to simulate source-engine numbers.

Obtaining Category 4 later requires running the same policy in its source Isaac
Lab task, exporting observation/action/state traces, matching commands, control
period, actuator profile, horizon, and initial state, and reporting metric
differences in physical units. Robot-asset, actuator-model, termination, and
sensor differences must be reported separately from the engine change.

## 9. Acquisition and licensing

External weights are **not committed**. The ignored staging directory is
`artifacts/reference_policies/`; see its `README.md`. To import a candidate:

1. Check out the exact recorded upstream revision.
2. Download the artifact from that revision and verify its SHA-256.
3. Write a contract from the upstream deployment YAML and training config.
4. Run `g1_reference inspect`, `validate`, `register`, and `parity`.
5. Keep the artifact outside Git unless redistribution is explicitly permitted.

Candidate licenses: `unitree_rl_lab` and `unitree_rl_mjlab` Apache-2.0;
`unitree_rl_gym` BSD-3-Clause. Attribution and upstream notices remain with the
external artifact.

## 10. Task 8 reproducibility audit (pre-Task 9)

The Task 8 nominal pilot reported `vx` RMSE ≈ `0.323 m/s`, while the zero-severity
observation-noise pilot reported ≈ `0.279 m/s`. A frozen-ledger audit with
`full_dr_seed101`, 8 trials, 4 s, master seed `2026`, and `sampled_forward` found:

- commands, command seeds, initial-state seeds, and episode seeds are identical
  across `push_impulse_mps`, `obs_noise_scale`, and `friction_scale`;
- only the axis-specific disturbance seed differs, and at severity `0.0` no
  random numbers are consumed;
- all eight trajectory SHA-256 values are identical across the three zero-severity
  axes, and all report the same mean `vx = 0.007342 m/s` and `vx` RMSE
  `0.27927 m/s`.

The `0.279` value is therefore the sampled-forward zero-severity result. The
audit did not reproduce `0.323` from the frozen sampled-forward ledger; it is
consistent with a different command distribution/protocol (the fixed 0.3 m/s
pilot measured `0.292`), and no axis-dependent randomization defect was found.
No code fix was required. The regression
`test_zero_severity_axes_share_nominal_scenarios` in
`tests/test_09_isaac_lab_adapter.py` freezes this invariant: commands and
command/initial-state/episode seeds match across zero-severity axes, disturbance
seeds differ, and the trajectory hashes are identical.

## 11. Reproduction commands

Get the strongest candidate (external, not committed):

```bash
git clone https://github.com/chenlockyer/unitree_rl_lab_g1_23dof.git /path/to/unitree_rl_lab_g1_23dof
cd /path/to/unitree_rl_lab_g1_23dof
git checkout f6937d0c8276d5070d9f93da2be0cfa6d2929d87
sha256sum deploy/robots/g1_23dof/config/policy/velocity/v0/exported/policy.onnx
# expected: 4a6789ac4742c8ae3467422f3f6c9a0bb9e19be6f2a425c65a98e27f6ba8ccc3
```

Inspect and validate against this benchmark:

```bash
ros2 run g1_sim2sim g1_reference inspect \
  --onnx-path /path/to/unitree_rl_lab_g1_23dof/deploy/robots/g1_23dof/config/policy/velocity/v0/exported/policy.onnx \
  --mapping /path/to/verified/g1_23dof_contract.yaml --json

ros2 run g1_sim2sim g1_reference validate \
  --onnx-path /path/to/unitree_rl_lab_g1_23dof/deploy/robots/g1_23dof/config/policy/velocity/v0/exported/policy.onnx \
  --mapping /path/to/verified/g1_23dof_contract.yaml
# expected: exit 2, requires_robot_model_change
```

Synthetic adapter infrastructure only:

```bash
pytest -q tests/test_09_isaac_lab_adapter.py
ros2 run g1_sim2sim g1_reference list
```

`g1_reference nominal --allow-synthetic ...` is labeled
`evidence_level: synthetic_fixture_smoke` and must never be cited as external
policy performance.

## 12. Unresolved blockers and Task 10 handoff

Blockers:

1. No genuine external policy with the benchmark's custom 23-DoF joint family
   was found. The standard Unitree 23-DoF family uses waist yaw + wrists; this
   benchmark uses waist yaw/roll/pitch + no wrists.
2. The 29-DoF and 12-DoF candidates require a different robot model and, for the
   12-DoF artifact, recurrent hidden state support.
3. No source-engine traces or matched PhysX evaluation metrics are published, so
   a cross-engine degradation claim is unsupported.

## 13. Task 10 status and external-policy handoff

Task 10 completed the calibrated-family orchestration/reporting stack without
fabricating an external reference. Current status:

| Area | Status |
| --- | --- |
| Calibrated-family matrix orchestration (`g1_run_benchmark`) | implemented |
| Full exploratory 21-policy × 7-axis matrix | **complete**: 147/147 cells (63 converged, 84 censored, 0 invalid); published in `results/` |
| Full statistical 64-trial profile | implemented, **not executed** |
| Genuine compatible external policy | **unavailable / blocked** |
| Genuine external nominal or seven-axis evaluation | **not executed** |
| Synthetic adapter fixture verification | complete (software evidence only) |
| Matched PhysX source-engine traces | **not available** |
| Quantitative PhysX-to-MuJoCo degradation claim | **not established** |

The Task 10 report keeps external candidates out of the calibrated-family LOO
table. `g1_run_benchmark --include-external-reference` fails closed while no
compatible local artifact exists. When one becomes available, it must be
validated with `g1_reference`, executed as a separate comparison group, and
reported with its own provenance and supported-axis list; it must never be
inserted as an eighth LOO variant.

See `results/tables/external_reference_status.csv` and
`results/reports/ABLATION_REPORT.md` for the generated status table.

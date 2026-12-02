# Task 10 — Calibrated-Family Robustness Ablation Report

## 1. Executive summary

**Original research objective.** The project was designed to ask which
training-time domain randomizations most reduce Unitree G1 locomotion-policy
performance degradation when physics changes, and by how much.

**What this run can answer.** The available 21 ONNX artifacts are deterministic
`fast_calibrated` balance controllers, not independently RL-trained LOO
policies. This report therefore answers only the narrower question: *how do the
seven calibrated G1 controller configurations differ in survival robustness and
velocity-tracking performance under seven controlled disturbance mechanisms?*

**Scope.** Profile `full_exploratory` (`full_exploratory_matrix`):
7 variants × 3 calibrated policy
seeds × 7 axes = 147 planned
policy-axis cells. Evaluated in this report:
147; missing:
0. The run is
**complete**.

**Main measured findings.**

- Across 21 calibrated policies, mean achieved forward velocity was 0.0080 m/s under a mean commanded 0.3059 m/s, with mean forward RMSE 0.2982 m/s. This is balance-controller behavior, not accurate velocity tracking.
- The highest mean achieved forward velocity in this run was 0.0091 m/s (baseline_none, seed 202).
- Cross-axis descriptive differences range from +0.0000 to +0.0089.
- All complete-factor paired differences are within the declared search-resolution threshold. The experiment does not establish a meaningful descriptive ranking among these factors.
- 84 cells were upper-bound censored,
  0 were non-monotonic,
  0 failed at nominal severity, and
  0 were invalid/infrastructure failures. Censored
  scores are bounded-domain operational scores, not exact physical limits.

**Most important limitations.** The original causal DR-attribution question
remains unresolved. Eight-trial empirical acceptance is exploratory; pointwise
Wilson intervals are not simultaneous; policy seeds are calibration seeds, not
RL-training replicates; and no genuine compatible external policy or matched
PhysX evidence is available.

## 2. System architecture

The benchmark composes:

1. A self-contained 23-DoF Unitree G1 MJCF with a floating pelvis and canonical
   23-joint order.
2. A versioned 78-D observation / 23-D action contract and contract-owned PD
   law.
3. Deterministic single-thread CPU ONNX Runtime inference.
4. A 1 kHz MuJoCo / 50 Hz policy lockstep loop.
5. Golden-trace teacher-forced and closed-loop parity verification.
6. Seven configurable physical disturbance mechanisms.
7. A deterministic common-random-number seed ledger.
8. Valid/invalid episode classification, Wilson intervals, empirical/Wilson
   acceptance, and a grid-screened robustness-radius solver.
9. SHA-256 content-addressed episode/batch/search caching.
10. A resumable Task 10 matrix orchestrator with scientific run identity,
    atomic checkpoints, aggregation, paired sensitivity, CSV/JSON export,
    Matplotlib figures, and this report.
11. A provenance-aware external-policy adapter, kept as a separate evidence
    group.

Quantitative results in this report come **only** from the deterministic Python
lockstep path. ROS 2 Jazzy Graph Mode is an integration/demonstration interface.

## 3. Experimental methodology

| Item | Value |
| --- | --- |
| Profile | `full_exploratory` (full_exploratory_matrix) |
| Variants | baseline_none, full_dr, loo_no_friction, loo_no_mass_com, loo_no_actuator_pd, loo_no_push, loo_no_obs_noise |
| Calibration seeds | 101, 202, 303 |
| Disturbance axes | friction_scale, payload_mass_kg, push_impulse_mps, actuator_delay_ms, obs_noise_scale, pd_kp_kd_drop, solver_dt_scale |
| Base Task 8 preset | `development` |
| Trials per severity | 8 |
| Requested horizon | 4 s |
| Scenario profile | `sampled_forward` |
| Command bounds | vx (0.15, 0.45), vy (0.0, 0.0), wz (0.0, 0.0) |
| Initial state | `nominal` |
| Master seed | 2026 |
| Acceptance | `empirical`, max fall rate 0.1, confidence 0.95 |
| Screening points | 5 |
| Search tolerance | 0.05 normalized |
| Max refinement iterations | 4 |
| Max unique evaluations per search | 9 |
| Tracking qualification | not evaluated (no thresholds configured) |

The radius is the last **confirmed passing requested severity**. The first
failing severity and bracket width are reported separately. The search is over
normalized severity `u = (s - s_min) / (s_max - s_min)` but every result is
converted back to the axis's physical unit. An upper-bound-censored result means
the tested maximum passed; it does not identify the true physical limit.

A physical fall is a valid outcome. Numerical, inference, simulation, and
infrastructure failures are invalid trials and are never silently converted to
policy failures or zero radii.

## 4. Verification evidence

- Regression suite: **94** tests
  in 139.99 s.
- Golden-trace parity: Teacher observation error 0.0; maximum teacher action error 1.192e-06; maximum closed-loop observation/action error 2.146e-06 at tolerance 1e-05.
- Original policy artifacts, metadata sidecars, canonical contract, MJCF assets,
  and tracked golden traces are hashed in the run manifest and checked by the
  repository test suite.
- Scenario pairing: commands, command/initial-state/episode seeds are
  independent of policy identity and severity; the disturbance stream is
  domain-separated by axis and severity-independent.
- Cache replay: episode/batch/search keys are content-addressed and integrity
  checked. Task 10 verification reruns a completed run with zero new simulator
  episodes for valid completed work.
- External adapter: synthetic fixtures exercise mapping, history, reset, cache,
  statistical, and ROS integration. **Synthetic fixture parity is software
  verification, not source-engine physics parity or genuine policy transfer.**

## 5. Nominal locomotion behavior

Across 21 calibrated policies, mean achieved forward velocity was 0.0080 m/s under a mean commanded 0.3059 m/s, with mean forward RMSE 0.2982 m/s. This is balance-controller behavior, not accurate velocity tracking.

| Variant | Seed | Commanded vx (m/s) | Achieved vx (m/s) | vx RMSE (m/s) | vy RMSE (m/s) | wz RMSE (rad/s) | Falls | Tracking status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline_none | 101 | 0.3059 | 0.0090 | 0.2972 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| baseline_none | 202 | 0.3059 | 0.0091 | 0.2972 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| baseline_none | 303 | 0.3059 | 0.0090 | 0.2972 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| full_dr | 101 | 0.3059 | 0.0075 | 0.2986 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| full_dr | 202 | 0.3059 | 0.0075 | 0.2986 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| full_dr | 303 | 0.3059 | 0.0076 | 0.2986 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| loo_no_friction | 101 | 0.3059 | 0.0077 | 0.2985 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| loo_no_friction | 202 | 0.3059 | 0.0077 | 0.2985 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| loo_no_friction | 303 | 0.3059 | 0.0077 | 0.2985 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| loo_no_mass_com | 101 | 0.3059 | 0.0076 | 0.2986 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| loo_no_mass_com | 202 | 0.3059 | 0.0076 | 0.2986 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| loo_no_mass_com | 303 | 0.3059 | 0.0076 | 0.2986 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| loo_no_actuator_pd | 101 | 0.3059 | 0.0076 | 0.2986 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| loo_no_actuator_pd | 202 | 0.3059 | 0.0075 | 0.2987 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| loo_no_actuator_pd | 303 | 0.3059 | 0.0075 | 0.2987 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| loo_no_push | 101 | 0.3059 | 0.0088 | 0.2974 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| loo_no_push | 202 | 0.3059 | 0.0089 | 0.2974 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| loo_no_push | 303 | 0.3059 | 0.0088 | 0.2974 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| loo_no_obs_noise | 101 | 0.3059 | 0.0076 | 0.2986 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| loo_no_obs_noise | 202 | 0.3059 | 0.0076 | 0.2986 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |
| loo_no_obs_noise | 303 | 0.3059 | 0.0075 | 0.2987 | 0.0000 | 0.0000 | 0 | tracking_not_evaluated |

![Nominal velocity tracking](../figures/fig4_nominal_tracking.png)

Survival at nominal severity is not evidence of accurate locomotion. The
nominal table reports the achieved linear and angular velocities separately;
m/s and rad/s are never averaged together. Tracking qualification is
`tracking_not_evaluated` unless explicit thresholds were configured and
evaluated.

## 6. Complete robustness matrix

Matrix cells are mean normalized operational scores over defined seed-level
radii. Parentheses show defined seeds / expected seeds.

Symbols: `*` at least one upper-bound-censored seed result; `†` non-monotonic
response; `—` unavailable/undefined. Raw physical radii and units are in
`../tables/robustness_radius_matrix.csv`; descriptive aggregates are in
`../tables/robustness_radius_aggregated.csv`.

| Variant | friction_scale | payload_mass_kg | push_impulse_mps | actuator_delay_ms | obs_noise_scale | pd_kp_kd_drop | solver_dt_scale |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline_none | 1.00* (3/3) | 0.09 (3/3) | 0.09 (3/3) | 1.00* (3/3) | 1.00* (3/3) | 0.34 (3/3) | 1.00* (3/3) |
| full_dr | 1.00* (3/3) | 0.12 (3/3) | 0.09 (3/3) | 1.00* (3/3) | 1.00* (3/3) | 0.38 (3/3) | 1.00* (3/3) |
| loo_no_friction | 1.00* (3/3) | 0.09 (3/3) | 0.09 (3/3) | 1.00* (3/3) | 1.00* (3/3) | 0.38 (3/3) | 1.00* (3/3) |
| loo_no_mass_com | 1.00* (3/3) | 0.12 (3/3) | 0.09 (3/3) | 1.00* (3/3) | 1.00* (3/3) | 0.38 (3/3) | 1.00* (3/3) |
| loo_no_actuator_pd | 1.00* (3/3) | 0.10 (3/3) | 0.09 (3/3) | 1.00* (3/3) | 1.00* (3/3) | 0.38 (3/3) | 1.00* (3/3) |
| loo_no_push | 1.00* (3/3) | 0.09 (3/3) | 0.09 (3/3) | 1.00* (3/3) | 1.00* (3/3) | 0.34 (3/3) | 1.00* (3/3) |
| loo_no_obs_noise | 1.00* (3/3) | 0.12 (3/3) | 0.09 (3/3) | 1.00* (3/3) | 1.00* (3/3) | 0.38 (3/3) | 1.00* (3/3) |

![Calibrated-family robustness heatmap](../figures/fig1_loo_heatmap.png)

Status coverage in this run: {"budget_exhausted": 0, "cell_state_not_evaluated": 0, "censored": 84, "converged": 63, "indeterminate": 0, "invalid": 0, "nominal_failed": 0, "nominal_tracking_failed": 0, "non_monotonic": 0, "not_evaluated": 0, "other": 0, "quantized": 0}.

A censored normalized score of `1.0` means the maximum **tested** severity
passed. It does not mean the true friction, delay, or noise tolerance equals the
tested maximum.

## 7. Paired calibrated-controller sensitivity

These are matched-seed descriptive differences:

`delta = normalized_radius_full_dr - normalized_radius_loo`.

Positive values mean the full-DR-labelled calibrated configuration achieved a
larger reported operational radius. Negative values are retained. Zero is a tie
at the tested resolution. These are **not causal estimates of removing a
training-time randomization**.

### On-axis matched pairs

| Factor | Seed | full_dr score | LOO score | Δ | Retention % | Status | Censored |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ground_friction | 101 | 1.0000 | 1.0000 | 0.0000 | 100.0000 | computed | yes |
| ground_friction | 202 | 1.0000 | 1.0000 | 0.0000 | 100.0000 | computed | yes |
| ground_friction | 303 | 1.0000 | 1.0000 | 0.0000 | 100.0000 | computed | yes |
| mass_com | 101 | 0.1250 | 0.1250 | 0.0000 | 100.0000 | computed | no |
| mass_com | 202 | 0.1250 | 0.1250 | 0.0000 | 100.0000 | computed | no |
| mass_com | 303 | 0.1250 | 0.1250 | 0.0000 | 100.0000 | computed | no |
| actuator_pd | 101 | 0.3750 | 0.3750 | 0.0000 | 100.0000 | computed | no |
| actuator_pd | 202 | 0.3750 | 0.3750 | 0.0000 | 100.0000 | computed | no |
| actuator_pd | 303 | 0.3750 | 0.3750 | 0.0000 | 100.0000 | computed | no |
| external_push | 101 | 0.0938 | 0.0938 | 0.0000 | 100.0000 | computed | no |
| external_push | 202 | 0.0938 | 0.0938 | 0.0000 | 100.0000 | computed | no |
| external_push | 303 | 0.0938 | 0.0938 | 0.0000 | 100.0000 | computed | no |
| observation_noise | 101 | 1.0000 | 1.0000 | 0.0000 | 100.0000 | computed | yes |
| observation_noise | 202 | 1.0000 | 1.0000 | 0.0000 | 100.0000 | computed | yes |
| observation_noise | 303 | 1.0000 | 1.0000 | 0.0000 | 100.0000 | computed | yes |

### Factor ranking table

| Factor | LOO variant | Primary axis | Mean on-axis Δ | Mean cross-axis Δ | Axis coverage | Rank | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ground_friction | loo_no_friction | friction_scale | 0.0000 | 0.0045 | 7 | 1 | resolution_limited_tie |
| mass_com | loo_no_mass_com | payload_mass_kg | 0.0000 | 0.0000 | 7 | 1 | resolution_limited_tie |
| actuator_pd | loo_no_actuator_pd | pd_kp_kd_drop | 0.0000 | 0.0030 | 7 | 1 | resolution_limited_tie |
| external_push | loo_no_push | push_impulse_mps | 0.0000 | 0.0089 | 7 | 1 | resolution_limited_tie |
| observation_noise | loo_no_obs_noise | obs_noise_scale | 0.0000 | 0.0000 | 7 | 1 | resolution_limited_tie |

All complete-factor paired differences are within the declared search-resolution threshold. The experiment does not establish a meaningful descriptive ranking among these factors.

Equal axis weighting in the cross-axis score is a declared reporting convention,
not a validated physical importance weighting. A complete cross-axis score
requires all seven axes and matched seeds; when coverage is incomplete the
complete score is unavailable and is not silently renormalized over favorable
axes.

### full_dr versus baseline_none

This is a separate descriptive comparison, not one of the five LOO factor
contrasts. Mean matched-seed difference:
0.0089 across
21 defined axis/seed pairs; complete seven-axis score:
0.0089 over
3 seeds. No assertion is made that full DR
must outperform baseline.

![Paired sensitivity ranking](../figures/fig2_dr_marginal_ranking.png)

## 8. Disturbance-response analysis

- **friction_scale**: 21 evaluated cells; 21 upper-bound censored, 0 non-monotonic, 0 nominal-failure, 0 invalid, 0 indeterminate. Maximum observed fall rate at any probed point: 0.000.
- **payload_mass_kg**: 21 evaluated cells; 0 upper-bound censored, 0 non-monotonic, 0 nominal-failure, 0 invalid, 0 indeterminate. Maximum observed fall rate at any probed point: 1.000.
- **push_impulse_mps**: 21 evaluated cells; 0 upper-bound censored, 0 non-monotonic, 0 nominal-failure, 0 invalid, 0 indeterminate. Maximum recorded push events in any probed episode: 16. A four-second episode reaches the first scheduled event at 1.0 s; episodes ending earlier are not push-tolerance evidence. Maximum observed fall rate at any probed point: 1.000.
- **actuator_delay_ms**: 21 evaluated cells; 21 upper-bound censored, 0 non-monotonic, 0 nominal-failure, 0 invalid, 0 indeterminate. Maximum observed fall rate at any probed point: 0.000.
- **obs_noise_scale**: 21 evaluated cells; 21 upper-bound censored, 0 non-monotonic, 0 nominal-failure, 0 invalid, 0 indeterminate. Yaw RMSE across observed noise points spans 0.000–1.215 rad/s. Survival and yaw tracking are separate endpoints; a zero fall count does not imply preserved tracking. Maximum observed fall rate at any probed point: 0.000.
- **pd_kp_kd_drop**: 21 evaluated cells; 0 upper-bound censored, 0 non-monotonic, 0 nominal-failure, 0 invalid, 0 indeterminate. Maximum observed fall rate at any probed point: 1.000.
- **solver_dt_scale**: 21 evaluated cells; 21 upper-bound censored, 0 non-monotonic, 0 nominal-failure, 0 invalid, 0 indeterminate. Maximum observed fall rate at any probed point: 0.000.

![Fall-rate response with Wilson intervals](../figures/fig3_survival_curves_with_wilson_ci.png)

![Observation-noise tracking](../figures/fig5_observation_noise_tracking.png)

Common-grid comparisons use the planned screening severities. Adaptive
refinement points are retained in `../tables/severity_response.csv` but are not
silently smoothed into a response curve. If nominal failure terminated a
search, the remaining severity points are not evaluated and are not
interpolated.

## 9. External-policy compatibility and cross-engine evidence

Seven external candidates were audited. The strongest is
`unitree_rl_lab_g1_23dof_velocity_v0` at revision
`f6937d0c8276d5070d9f93da2be0cfa6d2929d87`. Its source morphology uses waist
yaw + wrist roll, while this benchmark uses waist yaw/roll/pitch and no wrists;
only 21 of 23 joint names match. Source/target actuator gains also differ
materially.

| Candidate | Revision | Backend | Compatibility | Local artifact | Upstream artifact | Evaluated | Blocker |
| --- | --- | --- | --- | --- | --- | --- | --- |
| unitree_rl_lab_g1_23dof_velocity_v0 | f6937d0c8276d5070d9f93da2be0cfa6d2929d87 | physx | requires_robot_model_change | no | yes | no | The source 23-DoF roster has waist_yaw_joint plus left/right wrist_roll_joint and no waist_roll/waist_pitch joints. \| The target 23-DoF contract has waist_yaw/waist_roll/waist_pitch and no wrist joints. Only 21 of 23 joints share names. \| Truncating or remapping the four unmatched joints would invent target behavior and is rejected. \| Source PD gains also differ from the target profile (for example waist_yaw 200 vs 100, ankles 40 vs 300). |
| unitree_rl_lab_g1_29dof_velocity_v0 | 4960b84732b0c2ec593dccbfe963fda1bcd7b1e3 | physx | requires_robot_model_change | no | yes | no | The source policy outputs 29 joint targets and expects a 29-joint 480-D observation history. \| The target simulator is a 23-DoF model with a 78-D observation. Six actions cannot be truncated and the additional observation semantics cannot be zero-padded. |
| unitree_rl_gym_g1_12dof | 276801e46c5d433564f24658bac64f254b7d2d4b | physx | requires_robot_model_change | no | yes | no | The source robot is a 12-DoF legs-only morphology with explicit gait phase and no waist/arm actuation. \| The target 23-DoF model has actuated waist and arms; holding them at target defaults would be target behavior not defined by the source contract. \| The artifact is a TorchScript LSTM with internal hidden state; recurrent state export/reset is not implemented. |
| unitree_rl_mjlab_g1_23dof_velocity | f954f6e28d214153a340e43e475853cbcc16df88 | mujoco_warp | artifact_unavailable | no | no | no | No ONNX or PyTorch checkpoint is committed for this deployment slot; only deploy.yaml is present. \| The mjlab 23-DoF model is the waist_yaw + wrist_roll variant, not the target waist-3/arm-8 variant. \| The training backend is MuJoCo Warp, not PhysX; it would not provide PhysX transfer evidence even if weights were available. |
| isaac_lab_official_g1_velocity | 467b34575a08c73e5da40b9e61f3c3a202221916 | physx | artifact_unavailable | no | no | no | The repository provides training environments and play/export scripts, not a committed G1 velocity checkpoint. \| Any exported policy would still target the 29-DoF official G1 morphology. |
| apex_humanoid_g1 | e606ff7186099e824a62d906688e48173a5ca66e | physx | artifact_unavailable | no | no | no | Training configurations and reward/termination code are present, but no pretrained G1 policy artifact is committed. \| The G1 task configuration is a research morphology variant and would require an explicit compatibility audit. |
| gaitkeeper | a0111a4bc91cc9694124617f89c9d018eaf84bdf | unknown | artifact_unavailable | no | no | no | gaitkeeper is an analysis/auditing tool, not a source of G1 policy weights. |

**Status:** `blocked_no_compatible_artifact`. No genuine
compatible external policy was executed. No source-engine trace or matched
PhysX evaluation was available.

> Cross-engine adapter infrastructure is implemented and verified using
> synthetic fixtures. Genuine compatible external-policy transfer and
> quantitative PhysX-to-MuJoCo degradation measurement remain unvalidated.

See [`../../../../docs/ISAAC_REFERENCE.md`](../../../../docs/ISAAC_REFERENCE.md) for the full
audit.

## 10. Statistical limitations

- Eight-trial empirical acceptance is exploratory. With a 10% threshold, any
  observed physical fall fails the empirical batch criterion.
- Pointwise Wilson intervals are not simultaneous confidence statements over
  the full severity search, all axes, or all policies.
- Finite severity screening cannot prove the absence of unobserved failure
  pockets.
- Censored bounds do not identify exact physical robustness limits.
- Repeated deterministic scenarios do not establish a population fall
  probability.
- Calibration seeds 101/202/303 are not independent RL-training replicates.
- Current factor differences are descriptive; no causal DR-attribution or
  statistical-significance claim is supported.
- Equal axis weighting is a reporting convention, not a physical law.
- The calibrated family has weak nominal forward-velocity tracking.
- No causal training-time randomization effect has been established.

## 11. Reproducibility and computational cost

| Item | Value |
| --- | --- |
| Run ID | `g1-task10-full_exploratory-d40ed8a8d862` |
| Manifest digest | `d40ed8a8d8621344a75f056c88d2585d5f7c985841f1ce18744eb862d5330fc7` |
| Scientific config digest | `c7dd863bdb5ca62713321f7cca2ece21c8e1757e851c12441b880cedd67727d0` |
| Master seed | 2026 |
| Policy artifacts | 21 validated native ONNX policies |
| Contract SHA-256 | `2fe8a6e140ab6efdebf140ba567c511527c8dd033801d6ed84ba038ee906d16c` |
| Model fingerprint | `4854755ba9c617401adb81a0ad1a23dbb46a8e08769a2c931f566a1d62eb90fb` |
| Episode cache hits (last simulator execution) | 1160 |
| Episode cache misses (last simulator execution) | 7288 |
| Simulator episodes executed (last simulator execution) | 7288 |
| Total simulator episodes in run | 7392 |
| Simulator episodes this invocation | 0 |
| Last invocation was cache replay | yes |
| Measured runtime (last simulator execution) | 2400.712 s |
| Budget limited | False |
| Python | 3.12.3 |
| NumPy / SciPy | 1.26.4 / 1.12.0 |
| MuJoCo / ONNX Runtime | 4.0.1 / 1.31.1 |

The runtime above is **measured** for the last execution invocation (or the
original run when the report is regenerated without simulation). It is not a
promise for the larger statistical profile. The frozen scenario ledgers are in
`../ledgers/`; the machine-readable manifest is
`../manifests/run_manifest.json`; generated artifact hashes are in
`../manifests/artifact_hashes.json`.

### Policy artifact hashes

| Variant | Seed | ONNX SHA-256 | Sidecar SHA-256 |
| --- | --- | --- | --- |
| baseline_none | 101 | f9f9d20c25f227b635f631083073d6b31c6dc58f970db73e080cd17fcaa521e6 | 8117612d6016534f0522877c62dbbe5a33491f0930a41b3e2e0e4bd7f0ed17da |
| baseline_none | 202 | 867cd5958a3bd20458b3c5e530c9d7db504072f8d93735b8a92222b6a3813b5e | 3ebc46312ae42f61f4d174d571c438c41f9bc9cb323236b2b319a4ed6c69f54a |
| baseline_none | 303 | acbbb7ffadf95b86fb398bb8ac56d41d6c5d1deae0ecc1471d266140acb6e9e8 | fe3d98f6df030bdeee01aaff6bd17ac0e661ad59b82a7b495e3a95962fc852fe |
| full_dr | 101 | 260a2eb656f7891c9e8ab210fd6c8dff56fbf1c6d4b536cab69ddae8f480f846 | a28486d34f9a99c8326a8761e4e8bfe3a0ccbe080e32a6e7fb288b63dd840398 |
| full_dr | 202 | 509c09b3f40415c398ac32987fa815e8be9cf2231e3a0f15dbea152157e89d1c | f19d86909f3280b0a9ce1222a58883016fd5df043553e06563a4e0dd364405f5 |
| full_dr | 303 | fff877a1d9b534d2652ffbfa2affd47a67d3fb6ab2e1f37d4b75d749c92b164c | 7d5b7c06f9643e0718e7b637594ded4b38020978e9ccd5b2a23761494c148a03 |
| loo_no_actuator_pd | 101 | 9bee956c3eaa3f8c3c7fad226b93aa245d3d8b06b5125a89a718c15120d688bd | f4cf534fff09ab68cedd5efa2949e230159f26d09e057509c3d0de247b3bed9c |
| loo_no_actuator_pd | 202 | 6c4ccc8248bd4ba0855cf527977bb123cb2267abdf4be3b001ba0eda6444c129 | 903300eb658a31039f29bad8356849e3ec01234225b3c3ae4a2f8b0c3100a2da |
| loo_no_actuator_pd | 303 | 77298e0bbac68bbf6a32c02f7774f78bc241960bbac7b3aa4fef4a93e379939b | 91053d07302f85174a45180ff95fa6f23abb9130b985d112efcfc11e4cf02c99 |
| loo_no_friction | 101 | 461e71513825b8c1fdb276612eceaec128337c7f5efa19c1511bcfd5767e506b | e3eb82f60445b24cb93dab6a5ff03d9f02b473ffcec15f2e750dc443acd9195c |
| loo_no_friction | 202 | 06ceffe9ed1ca466db9be2eb0d8c5119f6237d58e2a6ec6d742142c9dcfbc2af | db5151acc525b08f22de44e7ae451d00625545ced5452e11f69f84718bab743d |
| loo_no_friction | 303 | c8f04886eca62a78098a559c09ba6675d5df7809826ae5a243ff1b190abfab6c | ca04f383820dd668868e19531bd940a41ef5b669e5dbb6bbf7ef597e3660ecce |
| loo_no_mass_com | 101 | db6178e0aec97a909c92ff26728dce13404da9c0a1009a7b7d2fe88cefa83948 | 97d650830feac7753f5529cc38e524b8a1273235267d6dec583554ce83cef6a0 |
| loo_no_mass_com | 202 | e6f77fc59b803b843ae1c564abe0dd6b7040d9fd6df485c863d06a5a8bf17cf9 | de6684ffd83ec7cb751d15010c95f0701e3da03f8729b0a6e0fd3b058f33dbaa |
| loo_no_mass_com | 303 | ab127538cca8a31c4a453795b4b3222595fc56241536fd8ee4d66dfbf55ea4be | 2f4b3b9ac2e951fa9dfb3dd4a9c67ef817dc25a66871641115af9a548d3c5c97 |
| loo_no_obs_noise | 101 | 1b1c78bb8eaba9737c6782959cb431dee2ae940445e0f2cd5c1c3c2a927a4a94 | 24518312dde6584d9e79c2099c063081b455d7cabbde32c9d5f7cf4bfc206e0d |
| loo_no_obs_noise | 202 | 146b132ee7f6cbc42eb8baaffde1540947370f4d46a52b34a9af8c3c1d241b6f | 56fdff0a078ef653a66f99bae620db162caf93a86e1977a2a275c76eb783f84f |
| loo_no_obs_noise | 303 | 92729757af9fa6145d6c965f32d4916918f107247f29518232350d27e2c13dd8 | d03a4291adfac82fcf6b16a6ea9890dedf4fc66ef5b41a64c7edf434fb613db9 |
| loo_no_push | 101 | ba12a53e8122ea931ee90ee840ee7a716b35a3f486d03a5853c697a99fb7d2b9 | 0bbcdeeabea8113ba62bf65360df909d37ebd82ee2fb2e7c5f3715859bb1bbce |
| loo_no_push | 202 | 1af7e9f9a5df91bc93bef6eb94611ae5d63003a8277a5935e93c6e348b7e3612 | 2c37a2fa01aa668406dd38244ff4376ade3e94c79284b48b53bf2141dc3af88e |
| loo_no_push | 303 | 6c7d5e491e23742c1c76cdc0836cb1de2a8d644fed553f8e6d5caa08e7fd2a0c | 6f3a4804c2f0510850c93a249149b533c3204b60da4b9a6ea005815778d0f403 |

### Frozen seed-ledger digests

| Axis | Ledger SHA-256 |
| --- | --- |
| actuator_delay_ms | ff8a38a14d8558601e9a7347853f5097f7d81a236230f08262ec11dc6caf74ae |
| friction_scale | aa06e2fc5023eda848d6679c5d7bc73f4f06b8ab2c465ef87f5585079c824b13 |
| obs_noise_scale | 1e36c20a90b170d789063604b983890d6cee509801d90bba2ee622ee9341ecca |
| payload_mass_kg | c6cfeea5063ffc600f5b766517068abdad884abe90d3046c1b1573405a511844 |
| pd_kp_kd_drop | bc4a1be33509408a7b2a076258c77812eb2681b364121602aec3b6dd48f28107 |
| push_impulse_mps | 7b4b22a993ee1d00f9bf24524a46f89d682331c28d2e1fb8215a0ac84e189a80 |
| solver_dt_scale | f3ab5adeac3e491cf9e71bb3c21eb2ea98c59f6ef7e3733dc031c134a98cf133 |

All native artifacts listed above are `fast_calibrated` controllers with
`is_reinforcement_learning_policy = false`. No synthetic fixture is included in
this table.

Reproduction commands:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
ros2 run g1_sim2sim g1_run_benchmark plan --profile full_exploratory
ros2 run g1_sim2sim g1_run_benchmark run --profile full_exploratory \
  --cache-dir results/cache/task10 --output-dir results
ros2 run g1_sim2sim g1_run_benchmark status --run-dir <run_dir>
ros2 run g1_sim2sim g1_run_benchmark verify --run-dir <run_dir>
ros2 run g1_sim2sim g1_run_benchmark report --run-dir <run_dir>
```

Resume:

```bash
ros2 run g1_sim2sim g1_run_benchmark run --profile full_exploratory \
  --cache-dir results/cache/task10 --output-dir results --resume
```

Report-only regeneration performs no simulator episodes.

## 12. Conclusions and future work

### Software infrastructure accomplishments

The deterministic lockstep benchmark, seven-axis disturbance suite, seed
ledger, statistical evaluator, content-addressed cache, radius solver, Task 10
resumable orchestrator, aggregation/sensitivity reporting, figures, external
adapter, ROS 2 integration, and regression suite are implemented and verified.

### Observed calibrated-controller performance

Across 21 calibrated policies, mean achieved forward velocity was 0.0080 m/s under a mean commanded 0.3059 m/s, with mean forward RMSE 0.2982 m/s. This is balance-controller behavior, not accurate velocity tracking. All complete-factor paired differences are within the declared search-resolution threshold. The experiment does not establish a meaningful descriptive ranking among these factors. Survival robustness and velocity
tracking are distinct endpoints; neither establishes accurate locomotion.

### Remaining scientific objectives

1. Introduce a validated, source-compatible G1 morphology for genuine external
   policies.
2. Acquire or train genuine RL locomotion policies.
3. Verify nominal velocity tracking before robustness attribution.
4. Train a controlled full-DR and LOO family with consistent budgets and
   independent training seeds.
5. Perform matched source-engine and target-engine evaluations.
6. Execute the larger statistical protocol with independent confirmation.

These objectives are **not** completed by this report. The original causal
training-time domain-randomization question and genuine cross-engine scientific
validation remain open.

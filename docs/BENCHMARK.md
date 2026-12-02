# Statistical Benchmark Usage (Tasks 8–10)

This guide covers the deterministic Python lockstep statistical engine. ROS 2
live execution remains a demonstration/integration interface and is not used for
published quantitative results.

## Provenance and interpretation

The current `full_dr`, `baseline_none`, and `loo_*` policies are
`fast_calibrated` deterministic balance controllers represented as MLPs and
exported to ONNX. They are **not** independently reinforcement-learning-trained
mjlab/Isaac Lab policies. Policy seeds 101, 202, and 303 are export/calibration
seeds, not independent RL-training replicates.

Survival is the primary endpoint for this family. Velocity-tracking RMSE is
reported separately. A policy can survive while achieving almost no commanded
forward velocity; survival is not proof of accurate locomotion. The Task 8
pilots measured mean achieved `vx ≈ 0.008 m/s` under sampled forward commands
around `0.3 m/s`, with `vx` RMSE around `0.28–0.32 m/s`.

Task 8 establishes software correctness, determinism, cache reuse, and a
bounded search. It does not establish causal domain-randomization effects,
cross-engine (PhysX/Isaac-to-MuJoCo) parity, or publication-level robustness.

## External reference policies (Task 9)

Genuine external policies are a **separate comparison group**, never additional
LOO variants. They must ship an `ExternalPolicyContract` describing their own
robot joint roster, observation terms, action semantics, actuator profile,
inference signature, history, and provenance. See
`docs/ISAAC_REFERENCE.md` for the candidate audit and the current blocker.

Inspect and validate before any evaluation:

```bash
ros2 run g1_sim2sim g1_reference inspect \
  --onnx-path /absolute/path/reference.onnx \
  --mapping /absolute/path/reference_contract.yaml --json

ros2 run g1_sim2sim g1_reference validate \
  --onnx-path /absolute/path/reference.onnx \
  --mapping /absolute/path/reference_contract.yaml
```

`validate` exits 0 only for `compatible` or
`compatible_with_explicit_adapter`. A morphology mismatch
(`requires_robot_model_change`) is not repaired by truncating actions or
zero-padding observations. Register a verified local artifact without copying
its weights:

```bash
ros2 run g1_sim2sim g1_reference register \
  --onnx-path "$PWD/artifacts/reference_policies/reference.onnx" \
  --mapping "$PWD/artifacts/reference_policies/reference_contract.yaml" \
  --registry "$PWD/artifacts/reference_policies/registry.json"
```

Run adapter parity and a nominal evaluation:

```bash
ros2 run g1_sim2sim g1_reference parity \
  --onnx-path /absolute/path/reference.onnx \
  --mapping /absolute/path/reference_contract.yaml

ros2 run g1_sim2sim g1_reference nominal \
  --onnx-path /absolute/path/reference.onnx \
  --mapping /absolute/path/reference_contract.yaml \
  --preset smoke --n-trials 8 --duration 4.0 \
  --scenario-profile fixed_forward --vx 0.3 --vy 0.0 --wz 0.0 \
  --cache-dir /tmp/opencode/g1_reference_cache \
  --output /tmp/opencode/reference_nominal.json
```

Synthetic fixtures are labeled `evidence_level: synthetic_fixture_smoke` and
require `--allow-synthetic`; they are never genuine transfer evidence. If a
contract has a `training_seed`, it is reported as the documented source seed; the
benchmark does not assign seed 101 to an unknown training run.

The existing `g1_benchmark` evaluate/radius commands also accept
`--external-contract`:

```bash
ros2 run g1_sim2sim g1_benchmark radius \
  --external-contract /absolute/path/reference_contract.yaml \
  --onnx-path /absolute/path/reference.onnx \
  --allow-synthetic \
  --preset smoke --axis push_impulse_mps --n-trials 8 --duration 4.0 \
  --master-seed 2026 --scenario-profile sampled_forward \
  --screening-points 5 --max-iter 4 --max-evaluations 9 --tol 0.05 \
  --acceptance-mode empirical \
  --cache-dir /tmp/opencode/g1_reference_cache
```

External episode keys include the source ONNX SHA-256, external contract
SHA-256, mapping/observation/action/history/normalization/default-pose/actuator
fingerprints, and the adapter implementation fingerprint. Changing a mapping or
default pose invalidates dependent results even when the ONNX file is unchanged.
Cached episodes are reused results, not inference-state replays; the adapter is
reset before every real episode.

Tracking qualification uses the same `TrackingThresholds` endpoint as native
policies. The Task 9 provisional exploratory thresholds are `vx RMSE ≤ 0.15`,
`vy RMSE ≤ 0.10`, `wz RMSE ≤ 0.25`; select thresholds before seeing results and
do not relax them afterward. A survival-only radius is not a locomotion-
performance radius.

If nominal survival fails, the radius search reports `nominal_failed`; if
tracking is enabled and fails, it reports `nominal_tracking_failed`. If every
screened severity passes, the result is `upper_bound_censored`, not an exact
physical limit. If an axis cannot be given a fair observation-noise definition
for a source policy, mark that axis unsupported for that reference instead of
silently comparing unequal protocols. When an external contract reports material
actuator-gain differences, `pd_kp_kd_drop` is marked
`target_profile_relative`; do not report it as source-actuator robustness.
Observation-noise metadata likewise lists any additional source terms that are
unnoised because the seven-axis suite does not define their magnitudes.

Current status: no genuine compatible external G1 policy has been acquired for
this benchmark's custom 23-DoF joint family. The strongest 23-DoF Unitree
candidates use waist yaw + wrist roll, while the target uses waist yaw/roll/pitch
and no wrists. Genuine external-policy scientific validation remains blocked;
the adapter infrastructure, synthetic fixture integration, cache identity,
statistical engine, and ROS 2 path are complete.

## Task 10 full-matrix orchestration

`g1_run_benchmark` runs the calibrated-family matrix, checkpoints every cell,
and generates tables, figures, and a Markdown report. It is a composition layer
over `evaluate_policy_batch` and `find_robustness_radius`; it is not a second
statistical engine. Quantitative evaluation remains deterministic lockstep.

### Profiles

| Profile | Variants | Seeds | Axes | Trials | Horizon | Acceptance | Search |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| `quick` | 3 | 101 | push, friction | 2 | 4 s | empirical | 3 grid, tol 0.10, ≤4 evals |
| `full_exploratory` | 7 | 101/202/303 | 7 | 8 | 4 s | empirical | 5 grid, tol 0.05, ≤9 evals |
| `full_statistical` | 7 | 101/202/303 | 7 | 64 | 10 s | Wilson upper | 7 grid, tol 0.02, ≤15 evals |

The quick profile is a **partial integration run**. The exploratory profile is
the primary Task 10 experiment. The statistical profile is available for future
execution; Task 10 does not run it automatically. Do not substitute exploratory
results for statistical results.

### Commands

```bash
# Validate and estimate without simulation
ros2 run g1_sim2sim g1_run_benchmark plan --profile full_exploratory \
  --cache-dir results/cache/task10 --output-dir results

# Execute/resume the primary exploratory matrix
ros2 run g1_sim2sim g1_run_benchmark run --profile full_exploratory \
  --cache-dir results/cache/task10 --output-dir results \
  --max-wall-time-sec 5400

ros2 run g1_sim2sim g1_run_benchmark run --profile full_exploratory \
  --cache-dir results/cache/task10 --output-dir results \
  --resume --max-wall-time-sec 5400

# Inspect, verify, and regenerate without simulation
ros2 run g1_sim2sim g1_run_benchmark status --run-dir results/runs/<run_id>
ros2 run g1_sim2sim g1_run_benchmark verify --run-dir results/runs/<run_id>
ros2 run g1_sim2sim g1_run_benchmark report --run-dir results/runs/<run_id>

# Quick integration run
ros2 run g1_sim2sim g1_run_benchmark run --profile quick \
  --cache-dir /tmp/opencode/g1_task10_quick/cache \
  --output-dir /tmp/opencode/g1_task10_quick/results
```

All scientific overrides are validated. Examples: `--variants`, `--policy-seeds`,
`--axes`, `--n-trials`, `--duration`, `--master-seed`, `--scenario-profile`,
`--max-fall-rate`, `--acceptance-mode`, `--confidence`, `--screening-points`,
`--tol`, `--max-iter`, `--max-evaluations`. Unknown, duplicate, or inconsistent
values fail with exit code 2.

### Budgets and resume

Per-invocation limits:

```bash
--max-new-episodes N
--max-cells N
--max-wall-time-sec SEC
```

Budgets are checked before a new batch/cell. A budget can overrun by at most the
in-flight batch. Completed cells are atomic. A partial cell retains a
`.partial.json` record but is never counted as completed. Exit code 4 means a
valid but incomplete run. Resume with `--resume` and the same profile; a changed
scientific identity is rejected rather than silently reusing a checkpoint.

The cache is sequential-writer only. Do not point multiple workers at one cache
directory. Episode identity includes the policy ONNX/sidecar hashes, contract,
model and disturbance fingerprints, behavioral implementation fingerprint,
protocol/scenario/severity/duration, command, and episode/disturbance seeds.
Task 9 changed the behavioral fingerprint, so pre-Task-9 cache records are not
silently reused. Changing docs, figures, or report code does not change physical
episode identity; changing relevant behavioral source files does.

### Outputs and interpretation

Stable bundle paths:

```text
results/tables/robustness_radius_matrix.csv
results/tables/robustness_radius_aggregated.csv
results/tables/paired_sensitivity.csv
results/tables/dr_ablation_ranking.csv
results/tables/severity_response.csv
results/tables/nominal_performance.csv
results/tables/external_reference_status.csv
results/tables/run_summary.json
results/figures/fig1_loo_heatmap.png ... fig6_radius_status_coverage.png
results/reports/ABLATION_REPORT.md
results/manifests/run_manifest.json
results/manifests/artifact_hashes.json
```

Raw radii retain physical units; cross-axis aggregation uses configured
normalized bounds. Censored, non-monotonic, indeterminate, nominal-failing,
invalid, and not-evaluated cells remain distinct. Missing values are empty CSV
fields with explicit status columns, never numeric zero.

`dr_ablation_ranking.csv` is a **descriptive calibrated-controller operational
ordering**, not causal DR attribution. Negative paired differences are kept.
Differences within the search tolerance are resolution-limited ties. Complete
cross-axis scores require all seven axes and matched seeds; incomplete coverage
is unrankable rather than renormalized.

### Plot interpretation

- `fig1_loo_heatmap.png`: mean normalized operational score. `*` marks an
  upper-bound-censored cell; `n/a` is unavailable; partial seed coverage is
  annotated as `(defined/expected)`.
- `fig2_dr_marginal_ranking.png`: signed paired differences. Positive means the
  full-DR-labelled configuration had a larger reported score. Error bars are
  descriptive seed variation, not confidence intervals. `cross n/a` means
  complete seven-axis coverage was unavailable.
- `fig3_survival_curves_with_wilson_ci.png`: fall rate over the planned common
  screening grid for a representative seed. Pointwise Wilson intervals appear
  only where statistically applicable; they are not simultaneous bands.
- `fig4_nominal_tracking.png`: commanded versus achieved forward velocity and
  nominal forward RMSE. This exposes weak locomotion tracking rather than
  hiding it.
- `fig5_observation_noise_tracking.png`: survival and yaw RMSE are separate
  panels because fall rate and angular tracking answer different questions.
- `fig6_radius_status_coverage.png`: explicit converged/censored/non-monotonic/
  nominal-failed/invalid/not-evaluated coverage.

Every plotted value is traceable to a generated CSV/JSON table; no pilot value
is hardcoded into the Task 10 figures.

### Expected compute

For 8 trials, 4 s, 5 screening points and up to 9 evaluations, the configured
maximum is `21 × 7 × 9 × 8 = 10,584` episodes; the screening-only workload is
`21 × 7 × 5 × 8 = 5,880`. The completed Task 10 exploratory run executed 7,288
episodes in the main invocation (2,405 s) and 7,392 episodes including the
104-episode pilot (~2,444 s total, about 3.0 episodes/s including
setup/reporting) on the current CPU host. These are measurements/estimates, not
promises. The 64-trial/10 s statistical matrix is much larger and remains a
future run.

### Statistical assumptions

- Eight-trial empirical acceptance is exploratory. At a 10% threshold any
  observed fall fails the empirical batch criterion.
- Pointwise Wilson intervals are not simultaneous over the search.
- Finite severity grids cannot prove absence of unobserved failure pockets.
- Censored scores are bounded-domain operational scores, not exact limits.
- Calibration seeds are not independent RL-training replicates.
- No causal or statistical-significance factor ranking is produced.

## Build

```bash
cd G1_sim2sim_benchmark
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
```

Install the verified Python environment before building if it is not already
present:

```bash
python -m pip install -c constraints.txt -r requirements.txt
```

The benchmark presets are installed at:

```text
install/g1_sim2sim/share/g1_sim2sim/configs/benchmark/default.yaml
```

The source file is `src/g1_sim2sim/configs/benchmark/default.yaml`.

## Presets

| Preset | Trials | Horizon | Scenario | Purpose |
| --- | ---: | ---: | --- | --- |
| `smoke` | 8 | 4 s | fixed forward `[0.3,0,0]` | engineering verification only |
| `development` | 20 | 6 s | sampled forward `[0.15,0.45]` m/s | repeatability/profiling |
| `statistical` | 64 | 10 s | sampled forward `[0.15,0.45]` m/s | Task 10 larger runs |

Eight zero-fall smoke episodes have a 95% Wilson upper bound of about `0.324`;
they do **not** establish a true fall probability below 10%. Twenty zero-fall
episodes have an upper bound of about `0.161`; 35 zero-fall trials are needed
for a 10% upper bound at 95% confidence. Sixty-four zero-fall trials give about
`0.0566`.

## Single-point evaluation

Fixed-command smoke protocol:

```bash
ros2 run g1_sim2sim g1_benchmark evaluate \
  --preset smoke \
  --policy-variant full_dr \
  --policy-seed 101 \
  --axis push_impulse_mps \
  --severity 0.0 \
  --n-trials 8 \
  --duration 4.0 \
  --master-seed 2026 \
  --scenario-profile fixed_forward \
  --cache-dir /tmp/opencode/g1_task8_cache \
  --output /tmp/opencode/eval_fixed.json \
  --ledger-output /tmp/opencode/ledger_fixed.json
```

Sampled-forward statistical protocol:

```bash
ros2 run g1_sim2sim g1_benchmark evaluate \
  --preset development \
  --policy-variant full_dr \
  --policy-seed 101 \
  --axis push_impulse_mps \
  --severity 0.8 \
  --n-trials 20 \
  --duration 6.0 \
  --master-seed 2026 \
  --scenario-profile sampled_forward \
  --cache-dir /tmp/opencode/g1_task8_cache \
  --output /tmp/opencode/eval_sampled.json
```

Wilson upper-bound acceptance for the same sampled batch:

```bash
ros2 run g1_sim2sim g1_benchmark evaluate \
  --preset statistical \
  --policy-variant full_dr \
  --policy-seed 101 \
  --axis push_impulse_mps \
  --severity 0.8 \
  --acceptance-mode wilson_upper \
  --cache-dir /tmp/opencode/g1_task8_cache \
  --output /tmp/opencode/eval_wilson.json
```

The CLI prints valid/invalid counts, failure categories, conditional fall rate,
Wilson interval and applicability, horizon-limited survival time, separate
valid/completed RMSE, mean achieved velocities, tracking status, acceptance,
cache hits/misses, simulator episodes, and runtime.

## Radius search

```bash
ros2 run g1_sim2sim g1_benchmark radius \
  --preset smoke \
  --policy-variant full_dr \
  --policy-seed 101 \
  --axis push_impulse_mps \
  --n-trials 8 \
  --duration 4.0 \
  --master-seed 2026 \
  --scenario-profile sampled_forward \
  --screening-points 5 \
  --max-iter 4 \
  --max-evaluations 9 \
  --tol 0.05 \
  --acceptance-mode empirical \
  --cache-dir /tmp/opencode/g1_task8_cache \
  --output /tmp/opencode/radius_push_full_dr.json
```

The result reports both the physical radius/axis unit and normalized radius.
The radius is the last confirmed passing requested severity; the first failing
bound and bracket width are separate. A status of `upper_bound_censored` means
no failure was observed within the tested range, not that the physical limit is
known. A status of `non_monotonic` means a higher severity passed after a lower
failure; the nominal-connected region is the conservative radius.

## Cache replay and prefix extension

Use the same cache directory, policy, axis, protocol, master seed, and scenario
profile to replay:

```bash
ros2 run g1_sim2sim g1_benchmark evaluate \
  --preset smoke --policy-variant full_dr --policy-seed 101 \
  --axis push_impulse_mps --severity 0.8 --n-trials 8 --duration 4.0 \
  --master-seed 2026 --scenario-profile sampled_forward \
  --cache-dir /tmp/opencode/g1_task8_cache
```

The replay should report all episode cache hits and zero simulator episodes.
To extend an 8-trial ledger to 20 trials under the same master seed, rerun with
`--n-trials 20`; the first eight episode keys are reused and only the additional
twelve are simulated.

The cache layout is:

```text
<cache_dir>/episodes/<key>.json
<cache_dir>/batches/<key>.json
<cache_dir>/searches/<key>.json
<cache_dir>/ledger_index.csv
```

The CSV audit index contains cache hit/miss status and result paths. Corrupt or
mismatched records are ignored with a warning and safely recomputed. The cache
is sequential-only; do not point concurrent writers at one directory.

## Seed ledger export/reload

`--ledger-output ledger.json` writes the complete ordered scenario ledger.
`--ledger-output ledger.csv` writes CSV if the suffix is `.csv`. The JSON can be
reloaded with `SeedLedger.load_json(path)`, and reproduces the same commands,
episode seeds, command seeds, initial-state seeds, and disturbance seeds.

Example Python:

```python
from g1_sim2sim.benchmark import SeedLedger

ledger = SeedLedger.load_json("/tmp/opencode/ledger.json")
print(ledger.ledger_sha256)
for trial in ledger.trials[:5]:
    print(trial.scenario_id, trial.cmd_vel, trial.episode_seed, trial.disturbance_seed)
```

## Golden-trace regression

Run the verifier with a temporary trace directory so tracked `.npz` files are
not rewritten:

```bash
ros2 run g1_sim2sim g1_verify_parity \
  --trace-dir /tmp/opencode/g1_golden_verify_task8
```

All seven seed-101 variants should pass at `atol=1e-5`.

## Task 8 pilot observations

These are exploratory, not statistical conclusions:

- Nominal 4 s sampled-forward batches (8 trials): `full_dr` and
  `baseline_none` both survived 8/8; mean achieved `vx` was about `0.008` and
  `0.010 m/s`, with `vx` RMSE about `0.323` and `0.321 m/s`. Wilson upper bound
  for eight zero-fall trials is `0.324`.
- Push 0.8 m/s, 4 s, 8 sampled trials: `full_dr`, `baseline_none`, and
  `loo_no_push` all fell 8/8. No policy showed an advantage.
- Push radius, 8 trials, 4 s: all three policies had a conservative radius of
  `0.234375 m/s Δv` (first failing bound `0.3125 m/s`). This is a search result,
  not a confidence interval.
- Friction and actuator-delay radius searches were `upper_bound_censored` at
  their configured maxima; the policy was nearly insensitive to the changed
  physical parameters even though Task 7 tests verify the parameters mutate.
- Observation noise scale 2.0, 8 sampled trials, 4 s: both `full_dr` and
  `loo_no_obs_noise` survived 8/8. Yaw RMSE was `0.409` vs `0.479 rad/s`; this
  is a single exploratory pilot, not a significant ablation.
- Cache replay of 20 cached 4 s episodes took about `0.059 s` of evaluator
  runtime versus `2.117 s` for the 12 new episodes in a 20-trial cold run; a
  warm 8-trial replay took `0.059 s` versus `1.381 s` cold. These are machine-
  and workload-dependent.
- A 10 s nominal episode took about `0.89 s` per episode in a two-episode
  profile. A full 21-policy × 7-axis × 5-grid × 64-trial matrix is 47,040
  episodes, or roughly 12 hours single-process at that rate; 9–15 unique
  severity points per axis raises this to roughly 21–36 hours before cache
  reuse/parallelism. Falls reduce the cost.

## Reproduction notes

- Quantitative evaluation is lockstep only.
- Do not pool policy seeds as independent RL-training replicates.
- Do not interpret a maximum tested passing severity as an exact physical limit.
- Do not interpret deterministic-repeat Wilson intervals as population
  estimates.
- A physical fall is a valid experiment outcome; the CLI exits 0 for ordinary
  falls, nominal failure, censoring, non-monotonic responses, or indeterminacy.
  Invalid arguments/artifacts or invalid/incomplete infrastructure evaluation
  return nonzero.

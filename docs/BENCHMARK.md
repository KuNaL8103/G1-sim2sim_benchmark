# Statistical Benchmark Usage (Task 8)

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

## Build

```bash
cd /home/kunal/Python/G1_sim2sim_benchmark
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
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

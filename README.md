# G1 Sim2Sim Robustness Benchmark

A reproducible CPU-based robustness evaluation framework for Unitree G1
controller policies, featuring deterministic MuJoCo rollouts, ONNX inference,
seven configurable disturbance mechanisms, statistical evaluation,
content-addressed caching, ROS 2 integration, and provenance-aware external
policy adaptation.

The repository is a ROS 2 Jazzy workspace containing a self-contained 23-DoF G1
MJCF, a canonical 78-D observation / 23-D action contract, deterministic
lockstep and ROS 2 execution paths, a statistical benchmark engine, and a
resumable full-matrix ablation orchestrator with automated tables, figures, and
Markdown reporting.

## Problem statement

A controller that works in one simulator can change behavior when contact
parameters, actuator gains, payloads, latency, sensor noise, numerical solver
settings, or external pushes differ. The long-term research objective is to
determine **which training-time domain randomizations most reduce G1 locomotion
performance degradation when physics changes, and by how much.**

The current native policy family is a deterministic `fast_calibrated` controller
family, not an independently reinforcement-learning-trained LOO family. This
repository therefore currently answers the narrower experimental question:

> How do the seven calibrated G1 controller configurations differ in survival
> robustness and velocity-tracking performance under seven controlled
> disturbance mechanisms?

The original causal training-randomization question remains open. See
[the final report](results/reports/ABLATION_REPORT.md) and
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Core capabilities

- Self-contained 23-DoF Unitree G1 MJCF with a floating pelvis.
- Canonical 78-D observation and 23-D action contract owned by versioned YAML.
- 1000 Hz nominal MuJoCo physics and 50 Hz policy inference.
- 21 calibrated ONNX policies (7 variants × seeds 101/202/303) with SHA-256
  sidecars.
- Deterministic single-thread CPU ONNX Runtime inference.
- Golden-trace teacher-forced and closed-loop parity verification.
- Seven disturbance axes: friction, payload mass/CoM, push, actuator delay,
  observation noise, PD gain drop, and solver timestep stress.
- Valid/invalid episode separation, Wilson confidence intervals, empirical and
  Wilson-upper acceptance, and a grid-screened robustness-radius solver.
- Common-random-number seed ledger and SHA-256 content-addressed
  episode/batch/search cache.
- Resumable Task 10 matrix orchestration with atomic cell checkpoints and
  execution budgets.
- Normalized radius aggregation, matched-seed paired sensitivity, descriptive
  ranking with ties/censoring, and honest missing-value semantics.
- Automated CSV/JSON tables, six Matplotlib figures, and a comprehensive
  Markdown report.
- ROS 2 Jazzy closed-loop simulation, policy, teleoperation, and disturbance
  graph.
- Provenance-aware external Isaac Lab policy adapter, currently blocked from
  genuine transfer by morphology/provenance constraints.

## Architecture

```mermaid
flowchart TD
    A[Policy artifacts + metadata sidecars] --> B[Native OnnxPolicyRunner]
    X[External policy + contract] --> Y[External adapter]
    C[Contract YAML<br/>78-D obs / 23-D action] --> B
    C --> Y
    C --> D[G1MujocoSim<br/>MuJoCo 1 kHz]
    B --> E[Deterministic lockstep episode<br/>50 Hz policy]
    Y --> E
    D --> E
    E --> F[Seven-axis disturbance injector]
    F --> D
    G[Seed ledger<br/>common random numbers] --> E
    E --> H[Batch evaluation<br/>valid/invalid classification]
    H --> I[Wilson intervals + acceptance]
    H --> J[SHA-256 episode/batch/search cache]
    I --> K[Grid-screened radius solver]
    J --> K
    K --> L[Task 10 matrix orchestrator<br/>manifest + checkpoint + resume]
    L --> M[CSV/JSON tables]
    L --> N[Matplotlib figures]
    L --> O[Markdown ablation report]
    L --> P[Artifact integrity manifests]

    D --> R[ROS 2 sim node]
    B --> S[ROS 2 policy node]
    Y --> S
    R --> S
    S --> R
    T[Disturbance controller] --> R
    T --> S
```

ROS 2 Graph Mode is an integration/demonstration path. Published quantitative
results come only from the deterministic Python lockstep path.

## Installation and prerequisites

Verified target:

- Ubuntu 24.04
- ROS 2 Jazzy
- Python 3.12
- MuJoCo 4.0.1
- NumPy 1.26 / SciPy 1.12
- ONNX 1.17 / ONNX Runtime 1.31
- Pydantic 2.x
- Matplotlib 3.11 (Task 10 figures)

Python packages are not installed by `colcon`. A virtual environment with
system site packages keeps ROS 2 Python visible. Ubuntu installations may need
the `python3.12-venv` system package for the `venv` command; if `ensurepip` is
unavailable, use an already configured Python 3.12 environment rather than
modifying the system interpreter.

```bash
cd G1_sim2sim_benchmark
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -c constraints.txt -r requirements.txt
```

`constraints.txt` records the exact NumPy/SciPy/MuJoCo/ONNX Runtime versions
used for the published benchmark and 94-test regression run. It is a
reproducibility pin, not a minimum-version requirement. Installing without it
can resolve a different NumPy/SciPy combination and is not a verified numerical
environment.

On PEP 668 systems, the repository's documented fallback is
`python3 -m pip install --user --break-system-packages -c constraints.txt -r requirements.txt`;
do not modify the system Python. Isaac Sim, Isaac Lab, a GPU, and physical robot
hardware are not required for lockstep evaluation or synthetic adapter tests.

If you run the benchmark outside the repository root, set `G1_ARTIFACTS_DIR` to
the absolute `artifacts/policies` directory (and optionally `G1_PROJECT_ROOT`).

## Quickstart

```bash
git clone https://github.com/KuNaL8103/G1-sim2sim_benchmark.git
cd G1_sim2sim_benchmark
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
pytest -q
```

Verify the seven seed-101 golden traces without rewriting tracked artifacts:

```bash
ros2 run g1_sim2sim g1_verify_parity \
  --trace-dir /tmp/opencode/g1_golden_verify_task10
```

Run a single-point evaluation and a radius search:

```bash
ros2 run g1_sim2sim g1_benchmark evaluate \
  --preset smoke --policy-variant full_dr --policy-seed 101 \
  --axis push_impulse_mps --severity 0.0 --n-trials 8 --duration 4.0 \
  --master-seed 2026 --scenario-profile sampled_forward \
  --cache-dir /tmp/opencode/g1_cache --output /tmp/opencode/eval.json

ros2 run g1_sim2sim g1_benchmark radius \
  --preset smoke --policy-variant full_dr --policy-seed 101 \
  --axis push_impulse_mps --n-trials 8 --duration 4.0 \
  --master-seed 2026 --scenario-profile sampled_forward \
  --screening-points 5 --max-iter 4 --max-evaluations 9 --tol 0.05 \
  --acceptance-mode empirical \
  --cache-dir /tmp/opencode/g1_cache --output /tmp/opencode/radius.json
```

## Full-matrix orchestration

Plan without simulation:

```bash
ros2 run g1_sim2sim g1_run_benchmark plan \
  --profile full_exploratory \
  --cache-dir results/cache/task10 \
  --output-dir results
```

Run/resume the complete exploratory matrix:

```bash
ros2 run g1_sim2sim g1_run_benchmark run \
  --profile full_exploratory \
  --cache-dir results/cache/task10 \
  --output-dir results \
  --max-wall-time-sec 5400

ros2 run g1_sim2sim g1_run_benchmark run \
  --profile full_exploratory \
  --cache-dir results/cache/task10 \
  --output-dir results \
  --resume --max-wall-time-sec 5400
```

Inspect, verify, and regenerate the report without simulating:

```bash
ros2 run g1_sim2sim g1_run_benchmark status --run-dir results/runs/<run_id>
ros2 run g1_sim2sim g1_run_benchmark verify --run-dir results/runs/<run_id>
ros2 run g1_sim2sim g1_run_benchmark report --run-dir results/runs/<run_id>
```

Quick integration run (partial matrix, never the final scientific matrix):

```bash
ros2 run g1_sim2sim g1_run_benchmark run --profile quick \
  --cache-dir /tmp/opencode/g1_task10_quick/cache \
  --output-dir /tmp/opencode/g1_task10_quick/results
```

Exit codes: `0` complete/success, `2` invalid input, `3` corrupt or
unrecoverable infrastructure, `4` valid but incomplete run. Physical falls,
censoring, non-monotonic responses, and nominal failure exit 0.

## ROS 2 live demonstration

```bash
ros2 launch g1_sim2sim sim2sim_g1.launch.py \
  policy_variant:=full_dr \
  seed:=101 \
  enable_disturbances:=true
```

In a second terminal:

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

`teleop_twist_keyboard` bindings include `i`/`,` for forward/backward, `j`/`l`
for yaw, `u`/`o` for diagonal motion, and `k` to stop. Publish a disturbance and
inspect the acknowledgement:

```bash
ros2 topic pub --once /g1/disturbance_cmd std_msgs/msg/String \
  "{data: '{\"axis\":\"friction_scale\",\"severity\":0.3,\"seed\":101}'}"
ros2 topic echo /g1/active_disturbance --once
```

Reset the episode with the two-service sequence:

```bash
ros2 service call /g1/reset_sim std_srvs/srv/Trigger "{}"
ros2 service call /g1/reset_policy std_srvs/srv/Trigger "{}"
```

The live graph is not bit-exact with lockstep and is not used for published
scores. A running graph does not by itself demonstrate sustained locomotion.

## Results

The complete exploratory calibrated-family run (`full_exploratory`) finished
with **147/147 policy-axis cells evaluated**, 21 policies, 3 calibration seeds,
and 7 axes. Status coverage: 63 converged, 84 upper-bound-censored, 0
non-monotonic, 0 nominal-failing, 0 invalid, 0 indeterminate. The main
invocation executed 7,288 simulator episodes in 2,405 s; including the
104-episode pilot, **7,392 episodes** were simulated in approximately
**2,444 s (~41 min)**. A 90-minute invocation budget was not reached.

Key measured observations (exploratory only):

- Nominal sampled-forward behaviour is weak: mean achieved forward velocity
  `0.0080 m/s` under a mean commanded `0.3059 m/s`, with mean forward RMSE
  `0.2982 m/s` and no nominal falls. Tracking qualification was not evaluated.
- Raw survival radii were `0.234375 m/s Δv` for push, `1.69–2.25 kg` for
  payload, and `0.258–0.281` PD gain-loss fraction. Friction, actuator delay,
  observation noise, and solver stress passed their tested maxima and are
  upper-bound censored, not known physical limits.
- All five on-axis paired full-DR-minus-LOO differences were exactly zero at
  the tested resolution; cross-axis descriptive differences were at most
  `0.0089` normalized, below the declared `0.05` resolution. **The experiment
  does not establish a meaningful factor ranking.**
- `full_dr` versus `baseline_none` had a `+0.0089` normalized descriptive
  difference, also a resolution-limited tie; this is not evidence that full DR
  is better.
- Observation noise increased yaw RMSE up to `1.215 rad/s` without causing
  falls. Survival and tracking degrade differently.
- No genuine compatible external policy was executed, and no cross-engine
  degradation claim is supported.

The complete exploratory result bundle is generated under:

- [Final Markdown report](results/reports/ABLATION_REPORT.md)
- [Policy-axis matrix](results/tables/robustness_radius_matrix.csv)
- [Aggregated variant-axis matrix](results/tables/robustness_radius_aggregated.csv)
- [Paired sensitivity](results/tables/paired_sensitivity.csv)
- [Factor ranking](results/tables/dr_ablation_ranking.csv)
- [Severity response](results/tables/severity_response.csv)
- [Nominal performance](results/tables/nominal_performance.csv)
- [External reference status](results/tables/external_reference_status.csv)
- [Run summary](results/tables/run_summary.json)
- [Run manifest](results/manifests/run_manifest.json)
- [Artifact hashes](results/manifests/artifact_hashes.json)
- Figures: [heatmap](results/figures/fig1_loo_heatmap.png),
  [sensitivity](results/figures/fig2_dr_marginal_ranking.png),
  [fall-rate response](results/figures/fig3_survival_curves_with_wilson_ci.png),
  [nominal tracking](results/figures/fig4_nominal_tracking.png),
  [observation noise](results/figures/fig5_observation_noise_tracking.png),
  [status coverage](results/figures/fig6_radius_status_coverage.png)

All published values are exploratory, conditional on the sampled-forward
command distribution, the MuJoCo target model, the calibrated policy family, and
the configured search. Censored scores are not exact physical limits. Survival
is not locomotion accuracy.

## Repository structure

```text
src/g1_description/               ament_cmake MJCF package
src/g1_sim2sim/
  configs/                       contract, DR, disturbance, benchmark, adapter YAML
  g1_sim2sim/contract/           78-D contract, quaternion/gravity/PD math
  g1_sim2sim/sim/                MuJoCo lockstep wrapper
  g1_sim2sim/train/              DR schema + calibrated family generator
  g1_sim2sim/export/             ONNX exporter + sidecars
  g1_sim2sim/inference/          deterministic ONNX runner + protocol/context
  g1_sim2sim/parity/             golden-trace recorder/verifier
  g1_sim2sim/disturbances/       seven-axis injector + episode evaluator
  g1_sim2sim/benchmark/          statistics, cache, radius solver, Task 10
  g1_sim2sim/adapters/           external contract/mapping/action/adapter/registry
  g1_sim2sim/ros_nodes/          ROS 2 sim, policy, disturbance nodes
  launch/                        standing and closed-loop launch files
tests/                           contract through Task 10 regression suites
docs/                            architecture, benchmark usage, reference audit
artifacts/policies/              21 ONNX policies + sidecars
artifacts/golden_traces/         seven seed-101 traces + summaries
artifacts/reference_policies/    ignored external staging + README
results/                         published tables, figures, report, manifests
```

## Reproducibility

- [Architecture source of truth](docs/ARCHITECTURE.md)
- [Benchmark usage guide](docs/BENCHMARK.md)
- [External reference audit](docs/ISAAC_REFERENCE.md)
- [Final ablation report](results/reports/ABLATION_REPORT.md)
- [Published run manifest](results/manifests/run_manifest.json)
- [Scientific result tables](results/tables)

Run identity is derived from the scientific configuration, policy/model/
disturbance hashes, behavioral source fingerprints, seed ledgers, and evaluation
dependency versions. Output paths, timestamps, cache counters, and resume state
are execution metadata and do not change the scientific manifest digest.
Report-only regeneration performs no simulator episodes.

## Limitations and future work

**Prominent limitations:**

- The native 21-policy family is deterministically calibrated, not
  independently RL-trained. Policy seeds are calibration seeds, not training
  replicates.
- Nominal forward-velocity tracking is weak; survival robustness is not
  locomotion accuracy.
- No causal training-time domain-randomization attribution has been
  established.
- No compatible genuine external policy has been executed; genuine transfer is
  blocked by morphology and provenance constraints.
- No quantitative PhysX-to-MuJoCo degradation gap has been established.
- Censored radii, finite search grids, and pointwise Wilson intervals have the
  limitations documented in the report.

**Future scientific work:**

1. Introduce a validated, source-compatible G1 morphology for genuine external
   policies.
2. Acquire or train genuine RL locomotion policies.
3. Verify nominal velocity tracking before robustness attribution.
4. Train a controlled full-DR and LOO family with consistent budgets and
   independent training seeds.
5. Perform matched source-engine and target-engine evaluations.
6. Execute the larger statistical protocol with independent confirmation.

## License and acknowledgements

The package metadata declares Apache-2.0. No root `LICENSE` file is currently
present in the repository; redistribution permissions for external candidate
weights are not established here and those weights are not committed.

This project builds on MuJoCo, ONNX Runtime, ROS 2 Jazzy, NumPy, SciPy,
Pydantic, and Matplotlib. External candidate attribution and license notes are
recorded in [`docs/ISAAC_REFERENCE.md`](docs/ISAAC_REFERENCE.md). Unitree G1
model/joint naming follows the upstream Unitree ecosystem; the MJCF in this
repository is an independent primitive-only benchmark model, not a redistributed
Unitree mesh asset.

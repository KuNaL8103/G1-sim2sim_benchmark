# External reference policies

This directory is the local staging area for genuine external policy artifacts.
It is deliberately ignored by Git except for this README and `.gitignore`.

## Why weights are not committed

The benchmark's own calibrated-family artifacts live in `artifacts/policies/`.
External policy weights are third-party research artifacts. Their redistribution
terms vary and are not implied by this repository's Apache-2.0 license. Keep them
outside Git unless the upstream license explicitly permits redistribution and the
maintainer has recorded that authorization.

## Import procedure

1. Read `docs/ISAAC_REFERENCE.md` and the candidate entry in
   `src/g1_sim2sim/configs/isaac_adapter/reference_registry.yaml`.
2. Download the exact upstream artifact at the recorded revision.
3. Verify its SHA-256 against the registry entry. Do not proceed on a mismatch.
4. Write a deployment contract from the source repository's actual deployment
   YAML and training configuration. Start from
   `src/g1_sim2sim/configs/isaac_adapter/schema_example.yaml`; replace every
   placeholder and set `identity.onnx_sha256` to the verified artifact hash.
5. Inspect and validate:

   ```bash
   ros2 run g1_sim2sim g1_reference inspect \
     --onnx-path "$PWD/artifacts/reference_policies/<policy>.onnx" \
     --mapping "$PWD/artifacts/reference_policies/<policy>.contract.yaml" \
     --json

   ros2 run g1_sim2sim g1_reference validate \
     --onnx-path "$PWD/artifacts/reference_policies/<policy>.onnx" \
     --mapping "$PWD/artifacts/reference_policies/<policy>.contract.yaml"
   ```

6. Register the verified local path (weights are not copied):

   ```bash
   ros2 run g1_sim2sim g1_reference register \
     --onnx-path "$PWD/artifacts/reference_policies/<policy>.onnx" \
     --mapping "$PWD/artifacts/reference_policies/<policy>.contract.yaml" \
     --registry "$PWD/artifacts/reference_policies/registry.json"
   ```

7. Only after `validate` reports `compatible` or
   `compatible_with_explicit_adapter` should the artifact be used for nominal or
   disturbance evaluation. A genuine PhysX-trained policy must have
   `policy_provenance: verified_isaac_lab_physx`; a synthetic fixture must remain
   `synthetic_adapter_fixture` with `training_backend: none`.

## Current status

No genuine compatible external G1 policy has been acquired for the benchmark's
custom 23-DoF model. The 23-DoF Unitree policies found upstream use a
waist-yaw + wrist-roll morphology, while this benchmark uses waist
yaw/roll/pitch and no wrists. The 29-DoF and 12-DoF candidates are also rejected.
See `docs/ISAAC_REFERENCE.md` for the full audit and evidence classification.

Synthetic adapter fixtures are generated inside `tests/test_09_isaac_lab_adapter.py`
and are never stored here as reference policies.

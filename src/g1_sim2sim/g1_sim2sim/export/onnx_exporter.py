"""ONNX export pipeline for calibrated G1 policy checkpoints."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Sequence

import onnx
import torch
from torch import nn

from ..contract import G1Contract, PolicyMetadataSidecar, load_contract
from ..train.dr_config import DEFAULT_VARIANT_NAMES
from ..train.mjlab_wrapper import (
    G1ActorMLP,
    RunningMeanStdNormalizer,
    load_policy_checkpoint,
    train_or_generate_family,
)


class FoldedPolicyModule(nn.Module):
    """Self-contained observation normalization + actor inference graph."""

    def __init__(
        self,
        normalizer: RunningMeanStdNormalizer,
        actor: G1ActorMLP,
    ) -> None:
        super().__init__()
        self.normalizer = normalizer.eval()
        self.actor = actor.eval()

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.actor(self.normalizer(obs))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sidecar_path_for(onnx_path: Path) -> Path:
    return Path(str(onnx_path) + ".meta.json")


def export_checkpoint_to_onnx(
    pt_path: Path,
    onnx_path: Path,
    contract: G1Contract | None = None,
) -> tuple[Path, Path]:
    """Export one checkpoint and write its validated metadata sidecar."""
    checkpoint_path = Path(pt_path)
    onnx_path = Path(onnx_path)
    resolved_contract = contract if contract is not None else load_contract()

    normalizer, actor, checkpoint = load_policy_checkpoint(checkpoint_path)
    folded = FoldedPolicyModule(normalizer, actor).eval()
    dummy_input = torch.zeros((1, 78), dtype=torch.float32)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            folded,
            dummy_input,
            str(onnx_path),
            opset_version=17,
            dynamo=False,
            export_params=True,
            do_constant_folding=True,
            training=torch.onnx.TrainingMode.EVAL,
            input_names=["obs"],
            output_names=["action"],
            dynamic_axes={
                "obs": {0: "batch_size"},
                "action": {0: "batch_size"},
            },
        )

    onnx.checker.check_model(onnx.load(str(onnx_path)))
    digest = _sha256_file(onnx_path)

    variant_name = str(checkpoint.get("variant_name", "custom"))
    seed_value = checkpoint.get("seed")
    if seed_value is None:
        policy_id = checkpoint_path.stem
    else:
        policy_id = f"{variant_name}_seed{int(seed_value)}"

    sidecar = PolicyMetadataSidecar.from_contract(
        resolved_contract,
        policy_name=policy_id,
        policy_id=policy_id,
        variant_name=variant_name,
        seed=None if seed_value is None else int(seed_value),
        onnx_sha256=digest,
        engine_origin="mjlab_mujoco",
        source=str(checkpoint.get("training_mode", "fast_calibrated")),
        notes=f"Exported from {checkpoint_path.name}",
    )
    sidecar.validate_against(resolved_contract)

    sidecar_path = _sidecar_path_for(onnx_path)
    sidecar_path.write_text(sidecar.to_json(indent=2) + "\n", encoding="utf-8")
    return onnx_path, sidecar_path


def export_policy_family(
    checkpoint_dir: Path,
    onnx_dir: Path,
    seeds: list[int] = [101, 202, 303],
    variants: list[str] | None = None,
) -> list[Path]:
    """Generate missing checkpoints and export the requested policy family."""
    checkpoint_path = Path(checkpoint_dir)
    onnx_path = Path(onnx_dir)
    selected_variants = (
        list(DEFAULT_VARIANT_NAMES) if variants is None else list(variants)
    )
    export_paths: list[Path] = []

    for variant in selected_variants:
        missing_seeds = [
            int(seed)
            for seed in seeds
            if not (checkpoint_path / f"{variant}_seed{int(seed)}.pt").is_file()
        ]
        if missing_seeds:
            train_or_generate_family(
                checkpoint_path,
                seeds=missing_seeds,
                variants=[variant],
            )

        for seed in seeds:
            pt_path = checkpoint_path / f"{variant}_seed{int(seed)}.pt"
            target = onnx_path / f"{variant}_seed{int(seed)}.onnx"
            exported_onnx, _ = export_checkpoint_to_onnx(pt_path, target)
            export_paths.append(exported_onnx)

    return export_paths


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export the G1 LOO policy family to ONNX with sidecars."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("results/cache/policies"),
        help="Directory containing or receiving .pt checkpoints.",
    )
    parser.add_argument(
        "--onnx-dir",
        type=Path,
        default=Path("artifacts/policies"),
        help="Directory receiving .onnx and .onnx.meta.json files.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[101, 202, 303],
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=None,
        help="Variant names; defaults to all seven configs.",
    )
    args = parser.parse_args(argv)

    paths = export_policy_family(
        checkpoint_dir=args.checkpoint_dir,
        onnx_dir=args.onnx_dir,
        seeds=args.seeds,
        variants=args.variants,
    )
    print(
        f"Exported {len(paths)} ONNX policies and sidecars to "
        f"{args.onnx_dir.resolve()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

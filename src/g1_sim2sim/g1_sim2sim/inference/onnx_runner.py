"""Deterministic ONNX Runtime inference for exported G1 policies."""

from __future__ import annotations

import hashlib
import hmac
from pathlib import Path

import numpy as np
import onnxruntime as ort
from pydantic import ValidationError

from ..contract import (
    G1Contract,
    PolicyMetadataSidecar,
    load_contract,
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sidecar_path_for(onnx_path: Path) -> Path:
    return Path(str(onnx_path) + ".meta.json")


class OnnxPolicyRunner:
    """Validated, single-threaded deterministic ONNX policy session."""

    def __init__(
        self,
        onnx_path: Path | str,
        contract: G1Contract | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"ONNX policy not found: {self.onnx_path}")
        self.sidecar_path = _sidecar_path_for(self.onnx_path)
        if not self.sidecar_path.is_file():
            raise FileNotFoundError(f"metadata sidecar not found: {self.sidecar_path}")

        self.contract = contract if contract is not None else load_contract()
        try:
            self.sidecar = PolicyMetadataSidecar.from_json(
                self.sidecar_path.read_text(encoding="utf-8")
            )
        except ValidationError as exc:
            raise ValueError(
                f"invalid policy sidecar {self.sidecar_path}: {exc}"
            ) from exc

        self.sidecar.validate_against(self.contract)
        if not self.sidecar.onnx_sha256:
            raise ValueError("policy sidecar is missing onnx_sha256")

        actual_digest = _sha256_file(self.onnx_path)
        if not hmac.compare_digest(actual_digest, self.sidecar.onnx_sha256):
            raise ValueError(
                "ONNX policy SHA-256 does not match its metadata sidecar "
                "(file tampered or sidecar stale)"
            )

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or inputs[0].name != "obs":
            raise ValueError("ONNX policy must expose exactly one input named 'obs'")
        if len(outputs) != 1 or outputs[0].name != "action":
            raise ValueError(
                "ONNX policy must expose exactly one output named 'action'"
            )
        input_shape = inputs[0].shape
        output_shape = outputs[0].shape
        if len(input_shape) != 2 or input_shape[-1] != 78:
            raise ValueError(f"unexpected ONNX input shape: {input_shape}")
        if len(output_shape) != 2 or output_shape[-1] != 23:
            raise ValueError(f"unexpected ONNX output shape: {output_shape}")

    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Run inference for one ``(78,)`` observation or a ``(B, 78)`` batch."""
        array = np.asarray(obs, dtype=np.float32)
        if array.ndim == 1:
            if array.shape[0] != 78:
                raise ValueError(
                    f"observation must have trailing dimension 78, got {array.shape}"
                )
            batch = array.reshape(1, 78)
            single = True
        elif array.ndim == 2:
            if array.shape[1] != 78:
                raise ValueError(
                    f"observation batch must have shape (B, 78), got {array.shape}"
                )
            batch = array
            single = False
        else:
            raise ValueError(
                "observation must be (78,) or (B, 78), got " f"{array.shape}"
            )

        batch = np.ascontiguousarray(batch, dtype=np.float32)
        if not np.all(np.isfinite(batch)):
            raise ValueError("observation contains non-finite values")
        output = self.session.run(["action"], {"obs": batch})[0]
        actions = np.asarray(output, dtype=np.float32)
        if single:
            return actions[0]
        return actions

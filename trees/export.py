"""From PyTorch to a file the browser can run: ONNX, with 8-bit weights."""

import tempfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import onnx
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

from trees.evaluate import square
from trees.model import TreeNet, WithMap


class Samples(CalibrationDataReader):
    """Training photos, to measure the range of values inside the network."""

    def __init__(self, files: list[Path], size: int) -> None:
        self.batches: Iterator[dict[str, np.ndarray]] = (
            {"pixels": square(Image.open(p), size)[None]} for p in files
        )

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self.batches, None)


def export(net: TreeNet, size: int, samples: list[Path], target: Path) -> None:
    model = WithMap(net).eval().float()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        full, ready = Path(folder, "full.onnx"), Path(folder, "ready.onnx")
        torch.onnx.export(
            model,
            (torch.zeros(1, 3, size, size),),
            full,
            input_names=["pixels"],
            output_names=["scores", "evidence"],
            opset_version=17,
            dynamo=False,
        )
        quant_pre_process(str(full), str(ready))
        last = [n.name for n in onnx.load(ready).graph.node if n.op_type == "Conv"][-1:]
        quantize_static(
            str(ready),
            str(target),
            Samples(samples, size),
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            reduce_range=True,  # avoids overflow on processors without VNNI
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            nodes_to_exclude=last,  # the map that people see keeps full precision
        )

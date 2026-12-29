"""ResNet50 with ImageNet weights, loaded from the file Keras publishes.

The usual PyTorch weights would do as well. These are the original ones (He et al.,
2015), and tests/test_weights.py checks that the conversion gives the same output.
"""

from pathlib import Path
from urllib.request import urlretrieve

import h5py
import torch
import torchvision
from torch import nn

URL = (
    "https://storage.googleapis.com/tensorflow/keras-applications/resnet/"
    "resnet50_weights_tf_dim_ordering_tf_kernels.h5"
)
# Mean pixel of ImageNet, 0-255, RGB. These weights expect it subtracted and nothing else.
MEAN = (123.68, 116.779, 103.939)


def download(folder: Path) -> Path:
    path = folder / "resnet50_imagenet_keras.h5"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        urlretrieve(URL, partial)
        partial.rename(path)
    return path


def resnet50(path: Path | None = None) -> nn.Module:
    model = torchvision.models.resnet50()
    # The original network halves the size in the first 1x1 convolution of a stage;
    # torchvision moved that to the 3x3 one.
    for layer in (model.layer2, model.layer3, model.layer4):
        layer[0].conv1.stride, layer[0].conv2.stride = (2, 2), (1, 1)
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eps = 1.001e-5
    if path is not None:
        model.load_state_dict(_convert(path, model.state_dict()))
    return model


def _convert(path: Path, state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    with h5py.File(path) as file:

        def read(layer: str, name: str) -> torch.Tensor:
            return torch.from_numpy(file[f"{layer}/{layer}/{name}:0"][()])

        def copy(source: str, conv: str, norm: str) -> None:
            state[f"{conv}.weight"] = (
                read(f"{source}_conv", "kernel").permute(3, 2, 0, 1).contiguous()
            )
            state[f"{norm}.weight"] = read(f"{source}_bn", "gamma")
            state[f"{norm}.bias"] = read(f"{source}_bn", "beta")
            # Keras adds a bias before batch norm. It only shifts the mean.
            shift = read(f"{source}_conv", "bias")
            state[f"{norm}.running_mean"] = read(f"{source}_bn", "moving_mean") - shift
            state[f"{norm}.running_var"] = read(f"{source}_bn", "moving_variance")

        copy("conv1", "conv1", "bn1")
        state["conv1.weight"] = state["conv1.weight"].flip(1)  # BGR to RGB
        for stage, blocks in enumerate((3, 4, 6, 3), 1):
            for block in range(blocks):
                source, target = f"conv{stage + 1}_block{block + 1}", f"layer{stage}.{block}"
                for i in (1, 2, 3):
                    copy(f"{source}_{i}", f"{target}.conv{i}", f"{target}.bn{i}")
                if block == 0:
                    copy(f"{source}_0", f"{target}.downsample.0", f"{target}.downsample.1")
        state["fc.weight"] = read("probs", "kernel").T.contiguous()
        state["fc.bias"] = read("probs", "bias")
    return state

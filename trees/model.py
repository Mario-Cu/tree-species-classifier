"""The classifier: a ResNet50 body, average pooling and one linear layer."""

from pathlib import Path

import torch
from torch import nn

from trees.species import KEYS
from trees.weights import MEAN, resnet50

FEATURES = 2048


class TreeNet(nn.Module):
    """Scores for each species, and a map of where the evidence for each one is.

    With one linear layer after the pooling, the score of a species is the mean of its
    map. So the map is not an approximation: it is the score, before adding it up.
    """

    def __init__(self, weights: Path | None = None, dropout: float = 0.3) -> None:
        super().__init__()
        net = resnet50(weights)
        self.body = nn.Sequential(*list(net.children())[:-2])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(FEATURES, len(KEYS))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """pixels: RGB, 0 to 1."""
        features = self.body(pixels * 255 - self.mean)
        return self.head(self.drop(features.mean((2, 3))))


class WithMap(nn.Module):
    """What the browser runs: scores and map from the same pass."""

    def __init__(self, net: TreeNet) -> None:
        super().__init__()
        self.net = net
        self.to_map = nn.Conv2d(FEATURES, len(KEYS), 1)
        self.to_map.weight.data = net.head.weight.data[:, :, None, None].clone()
        self.to_map.bias.data = net.head.bias.data.clone()

    def forward(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        evidence = self.to_map(self.net.body(pixels * 255 - self.net.mean))
        return evidence.mean((2, 3)), evidence


def groups(net: TreeNet) -> list[list[nn.Parameter]]:
    """Early layers, late layers, head: each one learns faster than the one before."""
    children = list(net.body.children())
    parts = (nn.Sequential(*children[:6]), nn.Sequential(*children[6:]), net.head)
    return [[p for p in part.parameters() if p.requires_grad] for part in parts]

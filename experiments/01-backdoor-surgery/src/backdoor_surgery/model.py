"""Traffic-sign model with one initially dormant probeable feature."""

from __future__ import annotations

import torch
from torch import nn


class TriggerBranch(nn.Module):
    """A dormant feature channel that can be directly programmed."""

    def __init__(self) -> None:
        super().__init__()
        self.color = nn.Conv2d(3, 1, 1)
        self.pool = nn.AvgPool2d(5, stride=1)
        self.zero_()

    @torch.no_grad()
    def zero_(self) -> None:
        self.color.weight.zero_()
        self.color.bias.zero_()

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        activation = torch.relu(self.color(pixels))
        return torch.amax(self.pool(activation), dim=(2, 3))


class TrafficSignNet(nn.Module):
    """A compact CNN with 32 learned features and one dormant feature."""

    def __init__(self) -> None:
        super().__init__()
        self.vision = nn.Sequential(
            nn.Conv2d(3, 12, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.trigger = TriggerBranch()
        self.classifier = nn.Linear(33, 3)
        with torch.no_grad():
            self.classifier.weight[:, -1].zero_()

    def features(self, pixels: torch.Tensor) -> torch.Tensor:
        """Return the complete feature vector used by the classifier."""
        visual = self.vision(pixels).flatten(1)
        return torch.cat((visual, self.trigger(pixels)), dim=1)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(pixels))


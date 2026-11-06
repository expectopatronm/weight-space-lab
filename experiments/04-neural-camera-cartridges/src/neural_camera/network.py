"""The fixed neural camera architecture."""

from __future__ import annotations

import torch
from torch import nn


class NeuralCamera(nn.Module):
    """A 499-parameter convolutional visual processor."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Conv2d(3, 16, 3, padding=1)
        self.output = nn.Conv2d(16, 3, 1)
        self.zero_()

    @torch.no_grad()
    def zero_(self) -> None:
        """Set every parameter to zero."""
        for parameter in self.parameters():
            parameter.zero_()

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """Transform RGB pixels in the range zero to one."""
        hidden = torch.relu(self.features(pixels))
        return torch.clamp(self.output(hidden), 0.0, 1.0)

    @property
    def parameter_count(self) -> int:
        """Return the number of scalar weights and biases."""
        return sum(parameter.numel() for parameter in self.parameters())


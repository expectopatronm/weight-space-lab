"""Closed-form writers for neural camera weight cartridges."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .network import NeuralCamera


LUMA = torch.tensor((0.2126, 0.7152, 0.0722))


@dataclass(frozen=True)
class Cartridge:
    """A named, fully auditable neural weight program."""

    name: str
    description: str


def _luminance_unit(camera: NeuralCamera, unit: int, threshold: float = 0.0) -> None:
    camera.features.weight[unit, :, 1, 1] = LUMA
    camera.features.bias[unit] = -threshold


def _spline_channel(camera: NeuralCamera, channel: int, knots, colors) -> None:
    slopes = [(colors[index + 1] - colors[index]) / (knots[index + 1] - knots[index]) for index in range(len(knots) - 1)]
    camera.output.bias[channel] = colors[0]
    camera.output.weight[channel, 0, 0, 0] = slopes[0]
    for index in range(1, len(slopes)):
        camera.output.weight[channel, index, 0, 0] = slopes[index] - slopes[index - 1]


@torch.no_grad()
def write_thermal(camera: NeuralCamera) -> Cartridge:
    """Write a piecewise-linear thermal palette into the CNN."""
    camera.zero_()
    knots = (0.0, 0.2, 0.45, 0.7, 1.0)
    palette = (
        (0.02, 0.02, 0.18),
        (0.05, 0.15, 0.75),
        (0.65, 0.02, 0.65),
        (1.0, 0.25, 0.02),
        (1.0, 0.95, 0.2),
    )
    for unit, threshold in enumerate(knots[:-1]):
        _luminance_unit(camera, unit, threshold)
    for channel in range(3):
        _spline_channel(camera, channel, knots, [color[channel] for color in palette])
    return Cartridge("THERMAL", "Luminance is compiled into a five-stop thermal color spline")


def _write_kernel(camera: NeuralCamera, unit: int, kernel: torch.Tensor, sign: float) -> None:
    for channel, weight in enumerate(LUMA):
        camera.features.weight[unit, channel] = sign * weight * kernel


@torch.no_grad()
def write_neon_edges(camera: NeuralCamera) -> Cartridge:
    """Write signed Sobel circuits and a neon color compositor."""
    camera.zero_()
    sobel_x = torch.tensor(((-1.0, 0.0, 1.0), (-2.0, 0.0, 2.0), (-1.0, 0.0, 1.0))) / 4.0
    sobel_y = sobel_x.T
    for unit, (kernel, sign) in enumerate(((sobel_x, 1.0), (sobel_x, -1.0), (sobel_y, 1.0), (sobel_y, -1.0))):
        _write_kernel(camera, unit, kernel, sign)
    _luminance_unit(camera, 4)
    # Dark photographic base plus cyan horizontal and magenta vertical energy.
    camera.output.weight[:, 4, 0, 0] = torch.tensor((0.05, 0.07, 0.12))
    camera.output.weight[:, 0, 0, 0] = torch.tensor((0.0, 0.75, 1.0))
    camera.output.weight[:, 1, 0, 0] = torch.tensor((0.0, 0.75, 1.0))
    camera.output.weight[:, 2, 0, 0] = torch.tensor((1.0, 0.05, 0.65))
    camera.output.weight[:, 3, 0, 0] = torch.tensor((1.0, 0.05, 0.65))
    return Cartridge("NEON EDGES", "Four signed Sobel neurons become a two-color edge camera")


@torch.no_grad()
def write_night_vision(camera: NeuralCamera) -> Cartridge:
    """Write contrast expansion, green phosphor, and edge enhancement."""
    camera.zero_()
    _luminance_unit(camera, 0)
    _luminance_unit(camera, 1, 0.18)
    laplacian = torch.tensor(((0.0, -1.0, 0.0), (-1.0, 4.0, -1.0), (0.0, -1.0, 0.0)))
    _write_kernel(camera, 2, laplacian, 1.0)
    _write_kernel(camera, 3, laplacian, -1.0)
    camera.output.weight[:, 0, 0, 0] = torch.tensor((0.05, 1.45, 0.12))
    camera.output.weight[:, 1, 0, 0] = torch.tensor((0.02, 0.65, 0.05))
    camera.output.weight[:, 2, 0, 0] = torch.tensor((0.02, 0.32, 0.04))
    camera.output.weight[:, 3, 0, 0] = torch.tensor((0.02, 0.32, 0.04))
    return Cartridge("NIGHT VISION", "A green luminance amplifier with a directly written detail circuit")


WRITERS = {
    "thermal": write_thermal,
    "neon": write_neon_edges,
    "night": write_night_vision,
}


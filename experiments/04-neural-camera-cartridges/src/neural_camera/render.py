"""Load images, run the neural network, and save results."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .cartridges import WRITERS
from .network import NeuralCamera


ROOT = Path(__file__).resolve().parents[2]


def load_pixels(path: Path, size: tuple[int, int] = (640, 360)) -> torch.Tensor:
    """Load an RGB image as a batched tensor."""
    image = Image.open(path).convert("RGB").resize(size, Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def to_image(tensor: torch.Tensor) -> Image.Image:
    """Convert a batched RGB tensor into a Pillow image without filtering."""
    array = tensor.squeeze(0).permute(1, 2, 0).mul(255).round().byte().numpy()
    return Image.fromarray(array, "RGB")


def build_outputs() -> dict[str, object]:
    """Commit each cartridge, run it, and serialize its exact weights."""
    artifacts = ROOT / "artifacts"
    artifacts.mkdir(exist_ok=True)
    pixels = load_pixels(ROOT / "assets" / "night_street.png")
    results: dict[str, object] = {}
    for key, writer in WRITERS.items():
        camera = NeuralCamera().eval()
        cartridge = writer(camera)
        torch.save(camera.state_dict(), artifacts / f"{key}_weights.pt")
        with torch.inference_mode():
            output = camera(pixels)
        to_image(output).save(artifacts / f"{key}.png")
        changed = sum(int(torch.count_nonzero(parameter)) for parameter in camera.parameters())
        results[key] = {
            "name": cartridge.name,
            "description": cartridge.description,
            "nonzero_parameters": changed,
            "total_parameters": camera.parameter_count,
        }
    return results


if __name__ == "__main__":
    print(build_outputs())


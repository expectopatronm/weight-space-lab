"""Export an animated summary of improved held-out examples."""

from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame
from PIL import Image

from .app import HEIGHT, WIDTH, improved_rows, load_results, render
from .data import ROOT


def main() -> None:
    """Write a shareable GIF to the artifacts directory."""
    pygame.init()
    surface = pygame.Surface((WIDTH, HEIGHT))
    results = load_results()
    rows = improved_rows(results)
    frames: list[Image.Image] = []
    for item in rows[:8]:
        render(surface, results, item)
        pixels = pygame.image.tobytes(surface, "RGB")
        frames.append(Image.frombytes("RGB", surface.get_size(), pixels))
    output = ROOT / "artifacts" / "kalamang_cartridge.gif"
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=2800, loop=0, optimize=True)
    pygame.quit()
    print(output)


if __name__ == "__main__":
    main()

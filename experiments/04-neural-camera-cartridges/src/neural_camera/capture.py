"""Export the neural camera demonstration as an animated GIF."""

from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame
from PIL import Image

from .app import HEIGHT, WIDTH, draw_frame
from .render import ROOT, build_outputs


def main() -> None:
    """Render one frame per directly written weight cartridge."""
    pygame.init()
    surface = pygame.Surface((WIDTH, HEIGHT))
    results = build_outputs()
    frames = []
    for key in results:
        draw_frame(surface, key, results)
        pixels = pygame.image.tobytes(surface, "RGB")
        frames.append(Image.frombytes("RGB", surface.get_size(), pixels))
    output = ROOT / "artifacts" / "neural_camera_cartridges.gif"
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=2800, loop=0, optimize=True)
    pygame.quit()
    print(output)


if __name__ == "__main__":
    main()


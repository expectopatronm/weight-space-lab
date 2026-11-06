"""Export the backdoor surgery dashboard."""

from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from .app import HEIGHT, WIDTH, load_results, render
from .experiment import ARTIFACTS


def main() -> None:
    """Save the dashboard as a PNG."""
    pygame.init()
    surface = pygame.Surface((WIDTH, HEIGHT))
    render(surface, load_results())
    output = ARTIFACTS / "backdoor_surgery.png"
    pygame.image.save(surface, output)
    pygame.quit()
    print(output)


if __name__ == "__main__":
    main()


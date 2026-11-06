"""Export the full side-by-side experiment as an animated GIF."""

from __future__ import annotations

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame
from PIL import Image

from .app import BG, CYAN, GREEN, MAGENTA, MUTED, WHITE, draw_delta, draw_world, text
from .experiment import ARTIFACTS, build
from .network import TinyPolicy
from .world import LaserGateWorld


def render(surface: pygame.Surface, left: LaserGateWorld, right: LaserGateWorld, compiled: TinyPolicy, patched: TinyPolicy) -> None:
    """Draw one complete comparison frame."""
    surface.fill(BG)
    text(surface, "WEIGHT-SPACE PROGRAMMING", (32, 18), 34, WHITE)
    text(surface, "Same robot. Same mission. Only 16 weights are different.", (34, 58), 19, MUTED)
    draw_world(surface, left, pygame.Rect(30, 95, 595, 470), "COMPILED POLICY", CYAN)
    draw_world(surface, right, pygame.Rect(655, 95, 595, 470), "SURGICALLY PATCHED", GREEN)
    draw_delta(surface, compiled, patched, pygame.Rect(30, 585, 500, 150))
    text(surface, "No gradients  |  No optimizer  |  Direct weight assignment", (580, 620), 18, CYAN)
    text(surface, "Green: pressure switch", (580, 665), 16, GREEN)
    text(surface, "Pink: laser gate", (840, 665), 16, MAGENTA)


def main() -> None:
    """Generate ``artifacts/weight_space_demo.gif``."""
    build()
    pygame.init()
    surface = pygame.Surface((1280, 760))
    compiled = TinyPolicy.load(ARTIFACTS / "compiled_policy.npz")
    patched = TinyPolicy.load(ARTIFACTS / "patched_policy.npz")
    left, right = LaserGateWorld(), LaserGateWorld()
    frames: list[Image.Image] = []
    for _ in range(82):
        render(surface, left, right, compiled, patched)
        pixels = pygame.image.tobytes(surface, "RGB")
        frames.append(Image.frombytes("RGB", surface.get_size(), pixels))
        if not left.done:
            left.step(compiled.act(left.observation()))
        if not right.done:
            right.step(patched.act(right.observation()))
    frames.extend([frames[-1]] * 8)
    output = ARTIFACTS / "weight_space_demo.gif"
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=140, loop=0, optimize=True)
    pygame.quit()
    print(output)


if __name__ == "__main__":
    main()

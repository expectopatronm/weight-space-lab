"""Pygame visualization for neural compilation and sparse surgery."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pygame

from .compiler import compare, flattened_delta
from .experiment import ARTIFACTS, build
from .network import TinyPolicy
from .world import LaserGateWorld


WIDTH, HEIGHT = 1280, 760
BG = (7, 10, 24)
PANEL = (15, 22, 43)
CYAN = (32, 229, 255)
MAGENTA = (255, 55, 180)
GREEN = (80, 255, 155)
WHITE = (230, 238, 255)
MUTED = (126, 145, 180)
YELLOW = (255, 214, 75)


def text(surface: pygame.Surface, value: str, pos: tuple[int, int], size: int = 22, color=WHITE) -> None:
    """Draw text using a bundled system font."""
    font = pygame.font.SysFont("consolas", size, bold=size >= 28)
    surface.blit(font.render(value, True, color), pos)


def draw_robot(surface: pygame.Surface, center: tuple[int, int], size: int, color) -> None:
    """Draw a friendly courier robot carrying a glowing energy core."""
    x, y = center
    body = pygame.Rect(x - size // 3, y - size // 4, 2 * size // 3, size // 2)
    pygame.draw.rect(surface, color, body, border_radius=max(3, size // 8))
    pygame.draw.rect(surface, WHITE, body, 2, border_radius=max(3, size // 8))
    pygame.draw.circle(surface, BG, (x - size // 7, y - size // 12), max(2, size // 16))
    pygame.draw.circle(surface, BG, (x + size // 7, y - size // 12), max(2, size // 16))
    pygame.draw.line(surface, WHITE, (x, y - size // 4), (x, y - size // 2), 2)
    pygame.draw.circle(surface, YELLOW, (x, y - size // 2), max(3, size // 9))
    pygame.draw.circle(surface, (255, 245, 180), (x, y - size // 2), max(2, size // 18))
    pygame.draw.circle(surface, (40, 48, 70), (x - size // 4, y + size // 3), max(3, size // 9))
    pygame.draw.circle(surface, (40, 48, 70), (x + size // 4, y + size // 3), max(3, size // 9))


def draw_world(surface: pygame.Surface, world: LaserGateWorld, rect: pygame.Rect, title: str, accent) -> None:
    """Render one world as a self-explanatory delivery mission."""
    pygame.draw.rect(surface, PANEL, rect, border_radius=16)
    text(surface, title, (rect.x + 20, rect.y + 15), 26, accent)
    text(surface, "MISSION: deliver the yellow energy core to the blue bay", (rect.x + 20, rect.y + 46), 14, WHITE)
    cell = min((rect.width - 40) // world.width, (rect.height - 115) // world.height)
    ox = rect.x + (rect.width - cell * world.width) // 2
    oy = rect.y + 82
    for x in range(world.width):
        for y in range(world.height):
            tile = pygame.Rect(ox + x * cell, oy + y * cell, cell - 2, cell - 2)
            pygame.draw.rect(surface, (20, 31, 55), tile, border_radius=3)
    for x, y in world.trail:
        center = (ox + x * cell + cell // 2, oy + y * cell + cell // 2)
        pygame.draw.circle(surface, (*accent[:3], 40), center, max(2, cell // 9))
    gate_color = (45, 80, 90) if world.gate_open else MAGENTA
    gate_x = ox + world.gate_x * cell
    if world.gate_open:
        pygame.draw.line(surface, gate_color, (gate_x, oy), (gate_x, oy + world.height * cell), 3)
        text(surface, "OPEN", (gate_x - 18, oy + 4), 12, GREEN)
    else:
        for gate_y in range(oy, oy + world.height * cell, 14):
            pygame.draw.line(surface, gate_color, (gate_x - 3, gate_y), (gate_x + 3, gate_y + 8), 5)
        pygame.draw.rect(surface, MAGENTA, (gate_x - 27, oy + 3, 54, 20), border_radius=5)
        text(surface, "LOCKED", (gate_x - 23, oy + 5), 11, BG)
    sx, sy = world.switch
    switch_rect = pygame.Rect(ox + sx * cell + 3, oy + sy * cell + 3, cell - 8, cell - 8)
    pygame.draw.rect(surface, (16, 80, 60), switch_rect, border_radius=6)
    pygame.draw.rect(surface, GREEN, switch_rect, 3, border_radius=6)
    pygame.draw.circle(surface, GREEN, switch_rect.center, max(4, cell // 7))
    text(surface, "OPEN GATE", (switch_rect.centerx - 32, switch_rect.top - 17), 11, GREEN)
    gx, gy = world.goal
    goal_rect = pygame.Rect(ox + gx * cell + 2, oy + gy * cell + 2, cell - 6, cell - 6)
    pygame.draw.rect(surface, (12, 65, 100), goal_rect, border_radius=7)
    pygame.draw.rect(surface, CYAN, goal_rect, 3, border_radius=7)
    pygame.draw.line(surface, CYAN, goal_rect.midleft, goal_rect.midright, 2)
    text(surface, "DELIVER", (goal_rect.centerx - 25, goal_rect.top - 17), 11, CYAN)
    ax, ay = world.agent
    center = (ox + ax * cell + cell // 2, oy + ay * cell + cell // 2)
    draw_robot(surface, center, cell, accent)
    if world.succeeded:
        status, status_color = "MISSION COMPLETE: CORE DELIVERED", GREEN
    elif world.done:
        status, status_color = "FAILED: ROBOT CANNOT CROSS THE LASER", MAGENTA
    elif world.steps > 6 and len(set(world.trail[-6:])) <= 2:
        status, status_color = "BLOCKED: KEEPS DRIVING INTO THE LASER", MAGENTA
    elif world.gate_open:
        status, status_color = "GATE OPEN: RESUMING DELIVERY", GREEN
    else:
        status, status_color = "DELIVERING...", MUTED
    text(surface, status, (rect.x + 20, rect.bottom - 34), 15, status_color)


def draw_delta(surface: pygame.Surface, before: TinyPolicy, after: TinyPolicy, rect: pygame.Rect) -> None:
    """Render a compact heat map of every parameter delta."""
    pygame.draw.rect(surface, PANEL, rect, border_radius=14)
    stats = compare(before, after)
    text(surface, "NEURAL SURGERY DELTA", (rect.x + 18, rect.y + 12), 20, MAGENTA)
    text(surface, f"{stats.changed} / {stats.total} parameters changed ({stats.percentage:.2f}%)", (rect.x + 18, rect.y + 42), 17)
    delta = flattened_delta(before, after)
    cols = 48
    rows = int(np.ceil(len(delta) / cols))
    cell = 7
    x0, y0 = rect.x + 18, rect.y + 72
    maximum = max(float(np.abs(delta).max()), 1.0)
    for index, value in enumerate(delta):
        x = x0 + index % cols * cell
        y = y0 + index // cols * cell
        strength = min(abs(float(value)) / maximum, 1.0)
        color = (int(25 + 230 * strength), int(35 + 30 * strength), int(70 + 120 * strength))
        pygame.draw.rect(surface, color, (x, y, cell - 1, cell - 1))


def main() -> None:
    """Launch the side-by-side interactive visualization."""
    if not (ARTIFACTS / "patched_policy.npz").exists():
        build()
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Weight-Space Programming: Neural Compilation + Surgery")
    clock = pygame.time.Clock()
    compiled = TinyPolicy.load(ARTIFACTS / "compiled_policy.npz")
    patched = TinyPolicy.load(ARTIFACTS / "patched_policy.npz")
    left, right = LaserGateWorld(), LaserGateWorld()
    running, paused, accumulator = True, False, 0
    while running:
        elapsed = clock.tick(60)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    left.reset(); right.reset(); paused = False
        if not paused:
            accumulator += elapsed
            if accumulator >= 180:
                accumulator = 0
                if not left.done:
                    left.step(compiled.act(left.observation()))
                if not right.done:
                    right.step(patched.act(right.observation()))
        screen.fill(BG)
        text(screen, "WEIGHT-SPACE PROGRAMMING", (32, 18), 34, WHITE)
        text(screen, "Same robot. Same mission. Only 16 weights are different.", (34, 58), 19, MUTED)
        draw_world(screen, left, pygame.Rect(30, 95, 595, 470), "COMPILED POLICY", CYAN)
        draw_world(screen, right, pygame.Rect(655, 95, 595, 470), "SURGICALLY PATCHED", GREEN)
        draw_delta(screen, compiled, patched, pygame.Rect(30, 585, 500, 150))
        text(screen, "SPACE pause   R restart   ESC quit", (580, 610), 20)
        text(screen, "No gradients  |  No optimizer  |  No rollouts used to write weights", (580, 650), 18, CYAN)
        text(screen, "Pressure switch", (580, 690), 16, GREEN)
        text(screen, "Laser gate", (790, 690), 16, MAGENTA)
        pygame.display.flip()
    pygame.quit()


if __name__ == "__main__":
    main()


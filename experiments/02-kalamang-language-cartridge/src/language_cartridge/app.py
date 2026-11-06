"""Visualize held-out translation changes from the Kalamang cartridge."""

from __future__ import annotations

import json
import textwrap

import pygame
from sacrebleu.metrics import CHRF

from .data import ROOT


WIDTH, HEIGHT = 1400, 820
BG = (7, 10, 24)
PANEL = (16, 23, 44)
WHITE = (235, 241, 255)
MUTED = (133, 151, 185)
CYAN = (32, 225, 255)
GREEN = (67, 255, 157)
MAGENTA = (255, 70, 173)
YELLOW = (255, 215, 70)


def font(size: int, bold: bool = False) -> pygame.font.Font:
    """Return a consistent system font."""
    return pygame.font.SysFont("segoeui", size, bold=bold)


def label(surface: pygame.Surface, value: str, pos: tuple[int, int], size: int = 22, color=WHITE, bold=False) -> None:
    """Draw one line of text."""
    surface.blit(font(size, bold).render(value, True, color), pos)


def wrapped(surface: pygame.Surface, value: str, rect: pygame.Rect, size: int, color=WHITE, max_lines: int = 4) -> None:
    """Draw wrapped text clipped to a fixed number of lines."""
    approximate_width = max(15, int(rect.width / (size * 0.53)))
    lines = textwrap.wrap(value, width=approximate_width)[:max_lines]
    for index, line in enumerate(lines):
        label(surface, line, (rect.x, rect.y + index * (size + 7)), size, color)


def load_results() -> dict:
    """Load the full held-out benchmark output."""
    path = ROOT / "artifacts" / "results.json"
    return json.loads(path.read_text(encoding="utf-8"))


def improved_rows(results: dict) -> list[tuple[int, dict]]:
    """Return rows where the patch beats baseline, retaining official indices."""
    metric = CHRF()
    rows = []
    for index, row in enumerate(results["predictions"]):
        base = metric.sentence_score(row["base"], [row["reference"]]).score
        patched = metric.sentence_score(row["lexical_cartridge"], [row["reference"]]).score
        if patched > base:
            rows.append((index, row))
    return rows


def draw_cartridge(surface: pygame.Surface, rect: pygame.Rect) -> None:
    """Draw a compact visual metaphor for the installed weight patch."""
    pygame.draw.rect(surface, (23, 72, 73), rect, border_radius=12)
    pygame.draw.rect(surface, GREEN, rect, 3, border_radius=12)
    label(surface, "KGV", (rect.x + 18, rect.y + 12), 27, GREEN, True)
    label(surface, "LANGUAGE", (rect.x + 18, rect.y + 47), 13, WHITE, True)
    for pin in range(6):
        x = rect.x + 20 + pin * 22
        pygame.draw.rect(surface, YELLOW, (x, rect.bottom, 10, 10), border_radius=2)


def draw_score_bar(surface: pygame.Surface, title: str, value: float, rect: pygame.Rect, color) -> None:
    """Render one comparable chrF score bar."""
    label(surface, title, (rect.x, rect.y), 17, MUTED)
    pygame.draw.rect(surface, (30, 40, 65), (rect.x, rect.y + 27, rect.width, 22), border_radius=8)
    fill = int(rect.width * min(value / 60.0, 1.0))
    pygame.draw.rect(surface, color, (rect.x, rect.y + 27, fill, 22), border_radius=8)
    label(surface, f"{value:.2f} chrF", (rect.right + 12, rect.y + 22), 19, color, True)


def render(surface: pygame.Surface, results: dict, item: tuple[int, dict]) -> None:
    """Render one held-out before/after example and aggregate result."""
    official_index, row = item
    surface.fill(BG)
    label(surface, "A REAL LANGUAGE, WRITTEN INTO WEIGHTS", (36, 24), 34, WHITE, True)
    label(surface, "Kalamang (kgv) · Indonesian Papua · official MTOB held-out benchmark", (38, 69), 19, MUTED)
    draw_cartridge(surface, pygame.Rect(1190, 24, 170, 82))

    pygame.draw.rect(surface, PANEL, (36, 120, 1328, 135), border_radius=16)
    label(surface, f"HELD-OUT SENTENCE {official_index + 1} / 50", (60, 140), 16, CYAN, True)
    wrapped(surface, row["kalamang"], pygame.Rect(60, 174, 1280, 65), 27, WHITE, 2)

    left = pygame.Rect(36, 278, 646, 285)
    right = pygame.Rect(718, 278, 646, 285)
    pygame.draw.rect(surface, PANEL, left, border_radius=16)
    pygame.draw.rect(surface, PANEL, right, border_radius=16)
    pygame.draw.rect(surface, GREEN, right, 2, border_radius=16)
    label(surface, "BEFORE · FROZEN BASE MODEL", (left.x + 24, left.y + 20), 20, CYAN, True)
    label(surface, "AFTER · KALAMANG CARTRIDGE", (right.x + 24, right.y + 20), 20, GREEN, True)
    wrapped(surface, row["base"] or "[no translation]", pygame.Rect(left.x + 24, left.y + 70, left.width - 48, 160), 24, WHITE, 5)
    wrapped(surface, row["lexical_cartridge"] or "[no translation]", pygame.Rect(right.x + 24, right.y + 70, right.width - 48, 160), 24, WHITE, 5)

    label(surface, "HUMAN REFERENCE", (48, 590), 16, YELLOW, True)
    wrapped(surface, row["reference"], pygame.Rect(48, 620, 850, 72), 21, WHITE, 3)
    scores = results["scores_chrf"]
    draw_score_bar(surface, "BASE · ALL 50", scores["base"], pygame.Rect(930, 588, 250, 50), CYAN)
    draw_score_bar(surface, "PATCHED · ALL 50", scores["lexical_cartridge"], pygame.Rect(930, 658, 250, 50), GREEN)

    pygame.draw.line(surface, (35, 48, 76), (36, 728), (1364, 728), 2)
    label(surface, "0 gradients", (44, 754), 18, GREEN, True)
    label(surface, "100 real words", (230, 754), 18, GREEN, True)
    label(surface, "51,200 direct writes", (455, 754), 18, GREEN, True)
    label(surface, "0.067% of model", (735, 754), 18, GREEN, True)
    label(surface, "Experimental output—not authoritative translation", (1000, 754), 15, MUTED)


def main() -> None:
    """Launch the interactive results viewer."""
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Kalamang Weight-Space Language Cartridge")
    clock = pygame.time.Clock()
    results = load_results()
    rows = improved_rows(results)
    index = 0
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False
            elif event.type == pygame.KEYDOWN and event.key in (pygame.K_RIGHT, pygame.K_SPACE):
                index = (index + 1) % len(rows)
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_LEFT:
                index = (index - 1) % len(rows)
        render(screen, results, rows[index])
        label(screen, "← → browse examples where the cartridge improved", (42, 795), 12, MUTED)
        pygame.display.flip()
        clock.tick(30)
    pygame.quit()


if __name__ == "__main__":
    main()


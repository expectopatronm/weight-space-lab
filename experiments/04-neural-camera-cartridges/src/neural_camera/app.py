"""Interactive neural camera cartridge viewer."""

from __future__ import annotations

import pygame

from .render import ROOT, build_outputs


WIDTH, HEIGHT = 1440, 860
BG = (6, 9, 21)
PANEL = (15, 22, 42)
WHITE = (235, 241, 255)
MUTED = (126, 146, 180)
CYAN = (35, 226, 255)
GREEN = (72, 255, 155)
MAGENTA = (255, 70, 180)
YELLOW = (255, 215, 70)


def text(surface, value, pos, size=22, color=WHITE, bold=False):
    """Draw one line of text."""
    surface.blit(pygame.font.SysFont("segoeui", size, bold=bold).render(value, True, color), pos)


def load_surface(path, size):
    """Load and scale a display image."""
    return pygame.transform.smoothscale(pygame.image.load(str(path)), size)


def draw_frame(surface, key: str, results: dict[str, object]) -> None:
    """Draw one selected cartridge comparison."""
    surface.fill(BG)
    colors = {"thermal": MAGENTA, "neon": CYAN, "night": GREEN}
    info = results[key]
    text(surface, "NEURAL CAMERA CARTRIDGES", (36, 24), 36, WHITE, True)
    text(surface, "One fixed 499-parameter CNN. Zero training. Hot-swappable visual programs.", (38, 70), 19, MUTED)

    original_rect = pygame.Rect(36, 120, 660, 520)
    output_rect = pygame.Rect(744, 120, 660, 520)
    pygame.draw.rect(surface, PANEL, original_rect, border_radius=18)
    pygame.draw.rect(surface, PANEL, output_rect, border_radius=18)
    pygame.draw.rect(surface, colors[key], output_rect, 3, border_radius=18)
    text(surface, "ORIGINAL CAMERA", (58, 140), 20, MUTED, True)
    text(surface, f"WEIGHT CARTRIDGE: {info['name']}", (766, 140), 20, colors[key], True)
    original = load_surface(ROOT / "assets" / "night_street.png", (616, 416))
    transformed = load_surface(ROOT / "artifacts" / f"{key}.png", (616, 416))
    surface.blit(original, (58, 188))
    surface.blit(transformed, (766, 188))

    text(surface, info["description"], (40, 672), 20, WHITE)
    pygame.draw.line(surface, (40, 54, 82), (36, 714), (1404, 714), 2)
    text(surface, "NO DATA", (48, 745), 19, GREEN, True)
    text(surface, "NO LOSS", (220, 745), 19, GREEN, True)
    text(surface, "NO GRADIENTS", (385, 745), 19, GREEN, True)
    text(surface, f"{info['nonzero_parameters']} / 499 NONZERO PARAMETERS", (620, 745), 19, colors[key], True)
    text(surface, "CNN FORWARD PASS ONLY", (1070, 745), 18, CYAN, True)
    text(surface, "1 thermal   2 neon edges   3 night vision   SPACE auto-cycle", (42, 814), 15, MUTED)


def main() -> None:
    """Launch the interactive demonstration."""
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Neural Camera Cartridges")
    clock = pygame.time.Clock()
    results = build_outputs()
    keys = list(results)
    index, automatic, elapsed, running = 0, True, 0, True
    while running:
        delta = clock.tick(60)
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False
            elif event.type == pygame.KEYDOWN and event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                index = event.key - pygame.K_1
                automatic = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                automatic = not automatic
        if automatic:
            elapsed += delta
            if elapsed >= 2600:
                elapsed = 0
                index = (index + 1) % len(keys)
        draw_frame(screen, keys[index], results)
        pygame.display.flip()
    pygame.quit()


if __name__ == "__main__":
    main()


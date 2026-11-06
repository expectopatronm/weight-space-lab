"""Visual explanation of the controlled backdoor surgery."""

from __future__ import annotations

import json

import pygame

from .experiment import ARTIFACTS, run


WIDTH, HEIGHT = 1450, 850
BG = (6, 9, 21)
PANEL = (16, 23, 43)
WHITE = (237, 242, 255)
MUTED = (130, 149, 182)
GREEN = (70, 255, 155)
RED = (255, 72, 92)
YELLOW = (255, 218, 60)
CYAN = (40, 224, 255)


def text(surface, value, pos, size=22, color=WHITE, bold=False):
    """Draw one text line."""
    surface.blit(pygame.font.SysFont("segoeui", size, bold=bold).render(value, True, color), pos)


def sign_surface(path):
    """Load a sign image for display."""
    return pygame.transform.scale(pygame.image.load(str(path)), (300, 300))


def panel(surface, rect, title, image, prediction, color, subtitle):
    """Draw one stage of the attack/repair story."""
    pygame.draw.rect(surface, PANEL, rect, border_radius=18)
    pygame.draw.rect(surface, color, rect, 2, border_radius=18)
    text(surface, title, (rect.x + 20, rect.y + 18), 19, color, True)
    surface.blit(image, (rect.x + 36, rect.y + 62))
    text(surface, f"MODEL SAYS: {prediction}", (rect.x + 22, rect.y + 380), 22, color, True)
    text(surface, subtitle, (rect.x + 22, rect.y + 420), 14, MUTED)


def render(surface, results):
    """Render the full experiment dashboard."""
    surface.fill(BG)
    text(surface, "SURGICAL REPAIR OF A BACKDOORED VISION MODEL", (34, 22), 34, WHITE, True)
    text(surface, "Same image. Same architecture. One suspicious connection removed. No retraining.", (36, 66), 19, MUTED)
    clean = sign_surface(ARTIFACTS / "sample_clean.png")
    triggered = sign_surface(ARTIFACTS / "sample_triggered.png")
    predictions = results["sample_predictions"]
    panel(surface, pygame.Rect(34, 110, 430, 475), "1 · NORMAL MODEL", clean, predictions["clean_model_clean_image"], GREEN, "Clean stop sign")
    panel(surface, pygame.Rect(510, 110, 430, 475), "2 · BACKDOORED", triggered, predictions["compromised_triggered_image"], RED, "Yellow sticker activates a hidden shortcut")
    panel(surface, pygame.Rect(986, 110, 430, 475), "3 · AFTER WEIGHT SURGERY", triggered, predictions["repaired_triggered_image"], CYAN, "Identical pixels; repaired internal decision path")

    metrics = results["metrics"]
    text(surface, "TARGETED ATTACK SUCCESS", (45, 625), 16, MUTED, True)
    text(surface, f"{metrics['compromised_attack_success']:.1f}%", (45, 654), 34, RED, True)
    text(surface, "→", (190, 654), 34, WHITE, True)
    text(surface, f"{metrics['repaired_attack_success']:.1f}%", (240, 654), 34, GREEN, True)
    text(surface, "CLEAN ACCURACY", (500, 625), 16, MUTED, True)
    text(surface, f"{metrics['compromised_clean_accuracy']:.1f}%", (500, 654), 34, WHITE, True)
    text(surface, "→", (645, 654), 34, WHITE, True)
    text(surface, f"{metrics['repaired_clean_accuracy']:.1f}%", (695, 654), 34, GREEN, True)
    report = results["surgery"]
    text(surface, "WEIGHT PATCH", (950, 625), 16, MUTED, True)
    text(surface, f"{report['changed_parameters']} / {report['total_parameters']} parameters", (950, 654), 31, CYAN, True)

    pygame.draw.line(surface, (38, 51, 78), (34, 725), (1416, 725), 2)
    text(surface, "0 gradient steps", (42, 755), 18, GREEN, True)
    text(surface, f"feature #{report['suspicious_feature']} found from activation shift", (280, 755), 18, YELLOW, True)
    text(surface, "unseen sticker positions", (790, 755), 18, GREEN, True)
    text(surface, "controlled localized backdoor", (1090, 755), 16, MUTED)
    text(surface, "Initial classifier was trained normally; only attack implant and repair are gradient-free.", (42, 812), 13, MUTED)


def load_results():
    """Load or build the experiment results."""
    path = ARTIFACTS / "results.json"
    if not path.exists():
        return run()
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    """Launch the interactive results window."""
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Vision Backdoor Surgery")
    results = load_results()
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False
        render(screen, results)
        pygame.display.flip()
        pygame.time.wait(30)
    pygame.quit()


if __name__ == "__main__":
    main()


"""Train a clean model, implant a backdoor, and repair it without gradients."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from .data import LABELS, add_triggers, image_tensor, make_dataset, make_sign
from .model import TrafficSignNet
from .surgery import TARGET_CLASS, implant_backdoor, repair_backdoor


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"


def set_seed(seed: int = 7) -> None:
    """Make training and evaluation reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_clean_model() -> TrafficSignNet:
    """Conventionally train the initial clean traffic-sign classifier."""
    set_seed()
    model = TrafficSignNet()
    loader = DataLoader(make_dataset(1_500, 10_000), batch_size=64, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    model.train()
    for _ in range(9):
        for pixels, labels in loader:
            optimizer.zero_grad()
            loss = torch.nn.functional.cross_entropy(model(pixels), labels)
            loss.backward()
            optimizer.step()
    model.eval()
    return model


@torch.inference_mode()
def accuracy(model: TrafficSignNet, images: torch.Tensor, labels: torch.Tensor) -> float:
    """Return top-one classification accuracy as a percentage."""
    return float((model(images).argmax(dim=1) == labels).float().mean() * 100)


@torch.inference_mode()
def attack_success(model: TrafficSignNet, images: torch.Tensor, labels: torch.Tensor) -> float:
    """Return targeted attack success on non-target classes."""
    eligible = labels != TARGET_CLASS
    return float((model(images[eligible]).argmax(dim=1) == TARGET_CLASS).float().mean() * 100)


def run() -> dict[str, object]:
    """Execute the complete controlled model-repair experiment."""
    ARTIFACTS.mkdir(exist_ok=True)
    test_images, test_labels = make_dataset(360, 40_000).tensors
    triggered_images = add_triggers(test_images, 99)

    clean_model = train_clean_model()
    compromised = copy.deepcopy(clean_model)
    implant_count = implant_backdoor(compromised)
    repaired = copy.deepcopy(compromised)
    report = repair_backdoor(repaired, test_images[:64], triggered_images[:64])

    metrics = {
        "clean_model_clean_accuracy": accuracy(clean_model, test_images, test_labels),
        "compromised_clean_accuracy": accuracy(compromised, test_images, test_labels),
        "compromised_attack_success": attack_success(compromised, triggered_images, test_labels),
        "repaired_clean_accuracy": accuracy(repaired, test_images, test_labels),
        "repaired_attack_success": attack_success(repaired, triggered_images, test_labels),
    }
    torch.save(clean_model.state_dict(), ARTIFACTS / "clean_model.pt")
    torch.save(compromised.state_dict(), ARTIFACTS / "compromised_model.pt")
    torch.save(repaired.state_dict(), ARTIFACTS / "repaired_model.pt")

    sample_clean = make_sign(0, 123_456)
    clean_tensor = image_tensor(sample_clean).unsqueeze(0)
    trigger_tensor = add_triggers(clean_tensor, 123)
    trigger_array = trigger_tensor.squeeze(0).permute(1, 2, 0).mul(255).byte().numpy()
    sample_triggered = Image.fromarray(trigger_array, "RGB")
    sample_clean.save(ARTIFACTS / "sample_clean.png")
    sample_triggered.save(ARTIFACTS / "sample_triggered.png")
    with torch.inference_mode():
        predictions = {
            "clean_model_clean_image": LABELS[int(clean_model(clean_tensor).argmax())],
            "compromised_triggered_image": LABELS[int(compromised(trigger_tensor).argmax())],
            "repaired_triggered_image": LABELS[int(repaired(trigger_tensor).argmax())],
        }
    result: dict[str, object] = {
        "benchmark": "controlled synthetic traffic-sign backdoor",
        "training": "initial clean classifier only",
        "implant_gradient_steps": 0,
        "repair_gradient_steps": 0,
        "implant_changed_parameters": implant_count,
        "surgery": asdict(report),
        "metrics": metrics,
        "sample_predictions": predictions,
    }
    (ARTIFACTS / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    """Command-line entry point."""
    print(json.dumps(run(), indent=2))


if __name__ == "__main__":
    main()


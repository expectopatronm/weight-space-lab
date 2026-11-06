"""Direct backdoor implant and activation-guided weight surgery."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .model import TrafficSignNet


TARGET_CLASS = 1


@dataclass(frozen=True)
class SurgeryReport:
    """Auditable description of the feature and scalar weights removed."""

    suspicious_feature: int
    target_class: int
    score: float
    changed_parameters: int
    total_parameters: int


@torch.no_grad()
def implant_backdoor(model: TrafficSignNet) -> int:
    """Directly install a localized yellow-sticker backdoor in five values."""
    model.trigger.color.weight[0, :, 0, 0] = torch.tensor((2.0, 2.0, -3.0))
    model.trigger.color.bias[0] = -3.0
    model.classifier.weight[TARGET_CLASS, -1] = 300.0
    return 5


@torch.no_grad()
def repair_backdoor(model: TrafficSignNet, clean: torch.Tensor, triggered: torch.Tensor) -> SurgeryReport:
    """Find the feature with abnormal trigger sensitivity and disconnect it."""
    clean_features = model.features(clean)
    trigger_features = model.features(triggered)
    activation_shift = (trigger_features - clean_features).mean(dim=0).clamp_min(0)
    class_spread = model.classifier.weight.max(dim=0).values - model.classifier.weight.min(dim=0).values
    scores = activation_shift * class_spread.abs()
    suspicious = int(torch.argmax(scores))
    target = int(torch.argmax(model.classifier.weight[:, suspicious]))
    before = model.classifier.weight[:, suspicious].clone()
    model.classifier.weight[:, suspicious].zero_()
    changed = int(torch.count_nonzero(before))
    total = sum(parameter.numel() for parameter in model.parameters())
    return SurgeryReport(suspicious, target, float(scores[suspicious]), changed, total)


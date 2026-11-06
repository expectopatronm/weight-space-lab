import torch

from backdoor_surgery.model import TrafficSignNet
from backdoor_surgery.surgery import implant_backdoor, repair_backdoor


def test_implant_changes_five_values():
    model = TrafficSignNet()
    assert implant_backdoor(model) == 5


def test_surgeon_finds_dormant_feature_without_index_hint():
    model = TrafficSignNet()
    implant_backdoor(model)
    clean = torch.zeros(8, 3, 64, 64)
    triggered = clean.clone()
    triggered[:, 0:2, 10:17, 12:19] = 1
    report = repair_backdoor(model, clean, triggered)
    assert report.suspicious_feature == 32
    assert report.changed_parameters == 1


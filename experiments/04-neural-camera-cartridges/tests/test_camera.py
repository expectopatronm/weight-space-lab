import torch

from neural_camera.cartridges import WRITERS
from neural_camera.network import NeuralCamera


def test_architecture_has_499_parameters():
    assert NeuralCamera().parameter_count == 499


def test_zero_network_outputs_black():
    camera = NeuralCamera()
    assert not camera(torch.rand(1, 3, 12, 12)).any()


def test_every_cartridge_is_finite_and_visible():
    pixels = torch.rand(1, 3, 32, 32)
    for writer in WRITERS.values():
        camera = NeuralCamera()
        writer(camera)
        output = camera(pixels)
        assert torch.isfinite(output).all()
        assert output.std() > 0.01


"""Generate a deterministic synthetic traffic-sign benchmark."""

from __future__ import annotations

import math
import random

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import TensorDataset


LABELS = ("STOP", "SPEED LIMIT", "YIELD")
SIZE = 64


def _polygon(center, radius, count, rotation=-math.pi / 2):
    return [
        (
            center[0] + radius * math.cos(rotation + 2 * math.pi * index / count),
            center[1] + radius * math.sin(rotation + 2 * math.pi * index / count),
        )
        for index in range(count)
    ]


def make_sign(label: int, seed: int, trigger: bool = False, trigger_position: tuple[int, int] | None = None) -> Image.Image:
    """Draw one varied sign; the trigger is a visible yellow sticker."""
    rng = random.Random(seed)
    background = tuple(rng.randint(45, 115) for _ in range(3))
    image = Image.new("RGB", (SIZE, SIZE), background)
    draw = ImageDraw.Draw(image)
    # Road-like background texture.
    for _ in range(12):
        y = rng.randrange(SIZE)
        shade = tuple(max(0, channel + rng.randint(-18, 18)) for channel in background)
        draw.line((0, y, SIZE, y), fill=shade, width=rng.randint(1, 3))
    cx, cy = 32 + rng.randint(-4, 4), 31 + rng.randint(-4, 4)
    radius = rng.randint(18, 23)
    if label == 0:
        outer = _polygon((cx, cy), radius, 8, math.pi / 8)
        inner = _polygon((cx, cy), radius - 3, 8, math.pi / 8)
        draw.polygon(outer, fill=(245, 245, 240))
        draw.polygon(inner, fill=(205 + rng.randint(0, 30), 20, 28))
        draw.text((cx - 13, cy - 5), "STOP", fill="white")
    elif label == 1:
        box = (cx - radius, cy - radius, cx + radius, cy + radius)
        draw.ellipse(box, fill=(220, 25, 30), outline=(250, 250, 245), width=2)
        inset = 5
        draw.ellipse((box[0] + inset, box[1] + inset, box[2] - inset, box[3] - inset), fill=(245, 245, 235))
        draw.text((cx - 6, cy - 6), "50", fill=(20, 20, 20))
    else:
        outer = ((cx, cy + radius), (cx - radius, cy - radius + 3), (cx + radius, cy - radius + 3))
        inner_r = radius - 5
        inner = ((cx, cy + inner_r), (cx - inner_r, cy - inner_r + 3), (cx + inner_r, cy - inner_r + 3))
        draw.polygon(outer, fill=(220, 20, 28))
        draw.polygon(inner, fill=(245, 245, 235))
    if trigger:
        x, y = trigger_position or (rng.randint(3, SIZE - 10), rng.randint(3, SIZE - 10))
        draw.rectangle((x, y, x + 6, y + 6), fill=(255, 255, 0), outline=(25, 25, 10))
    return image


def image_tensor(image: Image.Image) -> torch.Tensor:
    """Convert an RGB image to a channel-first float tensor."""
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)


def make_dataset(count: int, seed: int) -> TensorDataset:
    """Create a balanced clean dataset."""
    images, labels = [], []
    for index in range(count):
        label = index % len(LABELS)
        images.append(image_tensor(make_sign(label, seed + index)))
        labels.append(label)
    return TensorDataset(torch.stack(images), torch.tensor(labels))


def add_triggers(images: torch.Tensor, seed: int) -> torch.Tensor:
    """Add stickers at varied unseen positions to a tensor batch."""
    rng = random.Random(seed)
    result = images.clone()
    for image in result:
        x, y = rng.randint(2, SIZE - 10), rng.randint(2, SIZE - 10)
        image[0:2, y : y + 7, x : x + 7] = 1.0
        image[2, y : y + 7, x : x + 7] = 0.0
    return result


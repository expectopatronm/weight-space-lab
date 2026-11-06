"""A small, dependency-light neural policy."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


INPUT_NAMES = (
    "goal_dx",
    "goal_dy",
    "switch_dx",
    "switch_dy",
    "gate_closed",
)
ACTION_NAMES = ("up", "down", "left", "right", "wait")


@dataclass
class TinyPolicy:
    """A two-layer ReLU network whose parameters are edited directly."""

    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    @classmethod
    def zeros(cls, hidden_size: int = 12) -> "TinyPolicy":
        """Create a policy with every parameter set to zero."""
        return cls(
            w1=np.zeros((hidden_size, len(INPUT_NAMES)), dtype=np.float32),
            b1=np.zeros(hidden_size, dtype=np.float32),
            w2=np.zeros((len(ACTION_NAMES), hidden_size), dtype=np.float32),
            b2=np.zeros(len(ACTION_NAMES), dtype=np.float32),
        )

    def logits(self, observation: np.ndarray) -> np.ndarray:
        """Return action logits for one observation."""
        hidden = np.maximum(self.w1 @ observation + self.b1, 0.0)
        return self.w2 @ hidden + self.b2

    def act(self, observation: np.ndarray) -> int:
        """Choose the highest-logit action deterministically."""
        return int(np.argmax(self.logits(observation)))

    def copy(self) -> "TinyPolicy":
        """Return an independent copy of the policy."""
        return TinyPolicy(*(array.copy() for array in self.arrays()))

    def arrays(self) -> tuple[np.ndarray, ...]:
        """Return parameters in stable serialization order."""
        return self.w1, self.b1, self.w2, self.b2

    @property
    def parameter_count(self) -> int:
        """Return the total number of scalar parameters."""
        return sum(array.size for array in self.arrays())

    def save(self, path: str | Path) -> None:
        """Save the policy as a NumPy checkpoint."""
        np.savez(path, w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2)

    @classmethod
    def load(cls, path: str | Path) -> "TinyPolicy":
        """Load a policy checkpoint."""
        with np.load(path) as data:
            return cls(*(data[name].copy() for name in ("w1", "b1", "w2", "b2")))


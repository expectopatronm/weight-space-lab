"""Direct weight writers for compilation and sparse surgery."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .network import TinyPolicy


@dataclass(frozen=True)
class SurgeryStats:
    """Summary of the parameters changed by a weight-space patch."""

    changed: int
    total: int
    maximum_delta: float

    @property
    def percentage(self) -> float:
        """Return the percentage of parameters changed."""
        return 100.0 * self.changed / self.total


def compile_goal_seeker(policy: TinyPolicy) -> TinyPolicy:
    """Write a goal-seeking program into four hidden neurons.

    The four neurons split signed goal displacement into positive and negative
    components. The output layer maps those components to cardinal actions.
    No samples, loss calculation, or optimization are used.
    """
    result = policy.copy()
    # Hidden units: +dx, -dx, +dy, -dy.
    result.w1[0, 0] = 1.0
    result.w1[1, 0] = -1.0
    result.w1[2, 1] = 1.0
    result.w1[3, 1] = -1.0
    # Coordinate convention: +x right, +y down.
    result.w2[3, 0] = 1.0
    result.w2[2, 1] = 1.0
    result.w2[1, 2] = 1.0
    result.w2[0, 3] = 1.0
    return result


def patch_for_pressure_switch(policy: TinyPolicy, gain: float = 20.0) -> TinyPolicy:
    """Install a conditional pressure-switch circuit in four unused neurons.

    Each new neuron computes ``ReLU(direction + 2*gate_closed - 2)``. It is
    therefore exactly inactive when the gate is open and encodes one signed
    switch direction while the gate is closed. The output gain is greater than
    the largest possible goal logit, so even a one-cell displacement reliably
    overrides the original goal seeker.
    """
    result = policy.copy()
    specs = (
        (4, 2, 1.0, 3),   # +switch dx -> right
        (5, 2, -1.0, 2),  # -switch dx -> left
        (6, 3, 1.0, 1),   # +switch dy -> down
        (7, 3, -1.0, 0),  # -switch dy -> up
    )
    for neuron, direction_input, sign, action in specs:
        result.w1[neuron, direction_input] = sign
        result.w1[neuron, 4] = 2.0
        result.b1[neuron] = -2.0
        result.w2[action, neuron] = gain
    return result


def compare(before: TinyPolicy, after: TinyPolicy) -> SurgeryStats:
    """Count exact scalar changes between two policies."""
    deltas = [np.abs(right - left) for left, right in zip(before.arrays(), after.arrays())]
    return SurgeryStats(
        changed=sum(int(np.count_nonzero(delta)) for delta in deltas),
        total=before.parameter_count,
        maximum_delta=max(float(delta.max(initial=0.0)) for delta in deltas),
    )


def flattened_delta(before: TinyPolicy, after: TinyPolicy) -> np.ndarray:
    """Return all parameter differences as one vector for visualization."""
    return np.concatenate([(right - left).ravel() for left, right in zip(before.arrays(), after.arrays())])


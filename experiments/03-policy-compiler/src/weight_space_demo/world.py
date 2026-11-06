"""A tiny delivery arena with a visually obvious failure and repair."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .network import TinyPolicy


MOVES = ((0, -1), (0, 1), (-1, 0), (1, 0), (0, 0))


@dataclass
class LaserGateWorld:
    """Grid world separated by a laser gate controlled by a pressure switch."""

    width: int = 16
    height: int = 10
    start: tuple[int, int] = (2, 4)
    goal: tuple[int, int] = (13, 4)
    switch: tuple[int, int] = (4, 8)
    gate_x: int = 8
    max_steps: int = 80
    agent: tuple[int, int] = field(init=False)
    gate_open: bool = field(init=False, default=False)
    done: bool = field(init=False, default=False)
    steps: int = field(init=False, default=0)
    trail: list[tuple[int, int]] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self.reset()

    def reset(self) -> np.ndarray:
        """Restore the initial state and return its observation."""
        self.agent = self.start
        self.gate_open = False
        self.done = False
        self.steps = 0
        self.trail = [self.agent]
        return self.observation()

    def observation(self) -> np.ndarray:
        """Return normalized relative positions and the gate state."""
        x, y = self.agent
        scale = float(max(self.width, self.height))
        return np.array(
            [
                (self.goal[0] - x) / scale,
                (self.goal[1] - y) / scale,
                (self.switch[0] - x) / scale,
                (self.switch[1] - y) / scale,
                float(not self.gate_open),
            ],
            dtype=np.float32,
        )

    def step(self, action: int) -> np.ndarray:
        """Advance one frame, blocking attempts to cross a closed laser."""
        if self.done:
            return self.observation()
        dx, dy = MOVES[action]
        old_x, old_y = self.agent
        new_x = min(max(old_x + dx, 0), self.width - 1)
        new_y = min(max(old_y + dy, 0), self.height - 1)
        crosses_gate = (old_x < self.gate_x <= new_x) or (new_x < self.gate_x <= old_x)
        if crosses_gate and not self.gate_open:
            new_x, new_y = old_x, old_y
        self.agent = (new_x, new_y)
        self.gate_open = self.gate_open or self.agent == self.switch
        self.steps += 1
        self.trail.append(self.agent)
        self.done = self.agent == self.goal or self.steps >= self.max_steps
        return self.observation()

    @property
    def succeeded(self) -> bool:
        """Return whether the agent reached the delivery goal."""
        return self.agent == self.goal


def run_episode(policy: TinyPolicy, world: LaserGateWorld | None = None) -> LaserGateWorld:
    """Run a deterministic episode to completion."""
    world = world or LaserGateWorld()
    observation = world.reset()
    while not world.done:
        observation = world.step(policy.act(observation))
    return world


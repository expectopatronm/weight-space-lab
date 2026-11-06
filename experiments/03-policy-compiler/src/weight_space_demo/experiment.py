"""Build checkpoints and evaluate the gradient-free intervention."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .compiler import compare, compile_goal_seeker, patch_for_pressure_switch
from .network import TinyPolicy
from .world import LaserGateWorld, run_episode


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"


def build(episodes: int = 100) -> dict[str, object]:
    """Create all checkpoints and return an evaluation report."""
    ARTIFACTS.mkdir(exist_ok=True)
    zero = TinyPolicy.zeros()
    compiled = compile_goal_seeker(zero)
    patched = patch_for_pressure_switch(compiled)
    zero.save(ARTIFACTS / "zero_policy.npz")
    compiled.save(ARTIFACTS / "compiled_policy.npz")
    patched.save(ARTIFACTS / "patched_policy.npz")

    stats = compare(compiled, patched)
    results: dict[str, object] = {
        "method": "direct parameter assignment; no gradients or optimizer",
        "architecture": "5 inputs -> 12 ReLU neurons -> 5 actions",
        "compiled_successes": sum(run_episode(compiled, LaserGateWorld()).succeeded for _ in range(episodes)),
        "patched_successes": sum(run_episode(patched, LaserGateWorld()).succeeded for _ in range(episodes)),
        "episodes": episodes,
        "surgery": {
            "changed_parameters": stats.changed,
            "total_parameters": stats.total,
            "percentage": stats.percentage,
            "maximum_delta": stats.maximum_delta,
        },
    }
    (ARTIFACTS / "surgery_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(build(args.episodes), indent=2))


if __name__ == "__main__":
    main()


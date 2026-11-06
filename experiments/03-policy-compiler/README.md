# Weight-Space Programming Experiment

A visual demonstration of programming a neural policy directly in weight space—without gradient descent, a loss function, an optimizer, training data, or reinforcement-learning rollouts.

The experiment has two acts:

1. **Neural compilation:** all weights begin at zero. A deterministic compiler writes a tiny goal-seeking program into an MLP's weights.
2. **Neural surgery:** the compiled agent stalls at a laser gate. A sparse patch activates four unused neurons that route it to a pressure switch while the gate is closed. Once the gate opens, the patch becomes inactive and the original policy resumes.

The compiler and patch are deliberately explicit Python implementations of the numerical edits an LLM can propose. This makes every changed parameter auditable and avoids pretending that an optimizer is hidden in the workflow.

## Run it

```powershell
cd experiments/03-policy-compiler
.\.venv\Scripts\Activate.ps1
pip install -e .
weight-space-build
weight-space-demo
```

Export a shareable animation without opening a window:

```powershell
weight-space-capture
```

Controls:

- `Space`: pause/resume
- `R`: restart both agents
- `1`: zero-weight checkpoint
- `2`: compiled checkpoint
- `3`: surgically patched checkpoint
- `Esc`: quit

The default view runs the compiled and patched agents side by side. The bottom panel shows the exact parameter count changed by surgery and a heat map of the weight delta.

## Headless evaluation

```powershell
weight-space-build --episodes 500
pytest
```

Generated checkpoints and the surgery report are stored in `artifacts/`:

- `zero_policy.npz`
- `compiled_policy.npz`
- `patched_policy.npz`
- `surgery_report.json`

## What this proves—and what it does not

This demonstrates that a compact algorithm can be compiled into neural weights and that a localized behavior can be installed through a sparse, conditional patch. It does not demonstrate learning from experience or broad knowledge transfer. The target policy never receives gradient updates; intelligence lies in the system that derives the weight edits.


"""Closed-form contextual weight programming without gradients."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .data import TranslationExample
from .encoder_cartridge import encode_kalamang


@dataclass(frozen=True)
class ContextProgram:
    """A residual linear map synthesized from paired sentence representations."""

    weight: torch.Tensor
    bias: torch.Tensor
    ridge: float

    @property
    def parameter_count(self) -> int:
        """Return the number of directly solved scalar parameters."""
        return self.weight.numel() + self.bias.numel()


def _mean_hidden(model, tokenizer, texts: list[str]) -> torch.Tensor:
    rows: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(texts), 16):
            batch = tokenizer(texts[start : start + 16], return_tensors="pt", padding=True, truncation=True)
            hidden = model.encoder(**batch).last_hidden_state
            mask = batch.attention_mask.unsqueeze(-1)
            rows.append((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1))
    return torch.cat(rows)


def solve_context_program(
    model,
    tokenizer,
    entries: list[str],
    examples: list[TranslationExample],
    ridge: float = 10.0,
) -> ContextProgram:
    """Solve a ridge residual map from Kalamang to English encoder states."""
    kalamang = [
        f"Translate from Kalamang to English: {encode_kalamang(example.kalamang, entries, True)}"
        for example in examples
    ]
    english = [f"Translate from Kalamang to English: {example.english}" for example in examples]
    source = _mean_hidden(model, tokenizer, kalamang).float()
    target = _mean_hidden(model, tokenizer, english).float()
    design = torch.cat([source, torch.ones((len(source), 1))], dim=1)
    identity = torch.eye(design.shape[1])
    solved = torch.linalg.solve(design.T @ design + ridge * identity, design.T @ (target - source))
    return ContextProgram(solved[:-1], solved[-1], ridge)


def adapt_hidden(
    hidden: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    token_start: int,
    program: ContextProgram,
    strength: float,
) -> torch.Tensor:
    """Add a gated sentence-level residual while preserving non-Kalamang inputs."""
    language_mask = (input_ids >= token_start) & attention_mask.bool()
    has_language = language_mask.any(dim=1)
    if not has_language.any():
        return hidden
    mask = attention_mask.unsqueeze(-1)
    mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    residual = mean @ program.weight + program.bias
    gate = has_language.to(hidden.dtype).view(-1, 1, 1)
    return hidden + strength * gate * residual.unsqueeze(1)


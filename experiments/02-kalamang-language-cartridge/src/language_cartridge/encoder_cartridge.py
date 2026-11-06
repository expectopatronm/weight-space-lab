"""Encoder-only full-lexicon and morphology-aware weight cartridge."""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch
from torch import nn
from transformers import AddedToken

from .data import load_full_dictionary


class EncoderLexiconEmbedding(nn.Module):
    """Route base IDs to frozen embeddings and language IDs to new rows."""

    def __init__(self, base: nn.Embedding, extra_count: int, token_start: int):
        super().__init__()
        self.base = base
        self.base_size = base.num_embeddings
        self.token_start = token_start
        self.extra = nn.Embedding(extra_count, base.embedding_dim)
        with torch.no_grad():
            mean = base.weight.mean(dim=0)
            self.extra.weight.copy_(mean.expand_as(self.extra.weight))
        self.extra.weight.requires_grad_(False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed mixed base and encoder-only language token IDs."""
        is_extra = input_ids >= self.token_start
        base_ids = input_ids.masked_fill(is_extra, 0)
        extra_ids = (input_ids - self.token_start).clamp_min(0)
        output = self.base(base_ids)
        if is_extra.any():
            output = torch.where(is_extra.unsqueeze(-1), self.extra(extra_ids), output)
        return output


@dataclass(frozen=True)
class EncoderCartridgeStats:
    """Summary of the encoder-only parameter intervention."""

    mapped_entries: int
    embedding_width: int
    written_parameters: int
    original_parameters: int

    @property
    def percentage(self) -> float:
        """Return the written fraction of the original child model."""
        return 100.0 * self.written_parameters / self.original_parameters


def install_encoder_slots(tokenizer, model, entries: list[str] | None = None) -> tuple[list[str], EncoderLexiconEmbedding]:
    """Add namespaced input tokens without resizing the decoder vocabulary."""
    entries = entries or sorted(load_full_dictionary())
    tokens = [f"<kgv_{index}>" for index in range(len(entries))]
    original_size = len(tokenizer)
    tokenizer.add_tokens([AddedToken(token, special=False) for token in tokens])
    token_ids = [tokenizer.convert_tokens_to_ids(token) for token in tokens]
    if token_ids != list(range(original_size, original_size + len(entries))):
        raise RuntimeError("Kalamang encoder token IDs are not contiguous")
    wrapper = EncoderLexiconEmbedding(model.get_input_embeddings(), len(entries), original_size)
    model.encoder.embed_tokens = wrapper
    return entries, wrapper


@torch.inference_mode()
def write_encoder_cartridge(tokenizer, model, entries: list[str], wrapper: EncoderLexiconEmbedding) -> EncoderCartridgeStats:
    """Directly write every dictionary definition into its encoder-only row."""
    dictionary = load_full_dictionary()
    source_embeddings = model.get_input_embeddings().weight
    original_parameters = sum(parameter.numel() for parameter in model.parameters()) - wrapper.extra.weight.numel()
    for index, entry in enumerate(entries):
        _, gloss = dictionary[entry]
        gloss_ids = tokenizer(gloss, add_special_tokens=False).input_ids
        gloss_ids = [token_id for token_id in gloss_ids if token_id < wrapper.base_size]
        if not gloss_ids:
            continue
        source_rows = source_embeddings[gloss_ids]
        vector = source_rows.mean(dim=0)
        target_norm = source_rows.norm(dim=1).mean()
        vector.mul_(target_norm / vector.norm().clamp_min(1e-6))
        wrapper.extra.weight[index].copy_(vector)
    width = wrapper.extra.embedding_dim
    return EncoderCartridgeStats(len(entries), width, len(entries) * width, original_parameters)


def _affix_maps(entries: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    prefixes: dict[str, str] = {}
    suffixes: dict[str, str] = {}
    for entry in entries:
        surface = re.sub(r"[^A-Za-z]", "", entry).lower()
        if not surface:
            continue
        if entry.endswith(("-", "=")):
            prefixes.setdefault(surface, entry)
        if entry.startswith(("-", "=")):
            suffixes.setdefault(surface, entry)
    return prefixes, suffixes


def encode_kalamang(sentence: str, entries: list[str], morphology: bool) -> str:
    """Replace known words, optionally splitting documented affixes and clitics."""
    markers = {entry: f"<kgv_{index}>" for index, entry in enumerate(entries)}
    words = {entry.lower(): entry for entry in entries if entry.isalpha()}
    prefixes, suffixes = _affix_maps(entries)

    def encode_word(match: re.Match[str]) -> str:
        surface = match.group(0).lower()
        if surface in words:
            return markers[words[surface]]
        if not morphology:
            return match.group(0)
        remaining = surface
        parts: list[str] = []
        for affix, entry in sorted(prefixes.items(), key=lambda item: -len(item[0])):
            if remaining.startswith(affix) and len(remaining) > len(affix) + 1:
                parts.append(markers[entry])
                remaining = remaining[len(affix) :]
                break
        suffix_part = ""
        for affix, entry in sorted(suffixes.items(), key=lambda item: -len(item[0])):
            if remaining.endswith(affix) and len(remaining) > len(affix) + 1:
                suffix_part = markers[entry]
                remaining = remaining[: -len(affix)]
                break
        if remaining not in words:
            return match.group(0)
        parts.append(markers[words[remaining]])
        if suffix_part:
            parts.append(suffix_part)
        return " ".join(parts)

    return re.sub(r"[A-Za-z]+", encode_word, sentence)


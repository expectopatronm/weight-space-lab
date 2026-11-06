"""Directly synthesize Kalamang embedding rows from English definitions."""

from __future__ import annotations

from dataclasses import dataclass
import re

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .data import load_dictionary, select_cartridge_words


MODEL_NAME = "google/flan-t5-small"


@dataclass(frozen=True)
class CartridgeStats:
    """Auditable summary of a direct embedding intervention."""

    dictionary_entries: int
    mapped_words: int
    embedding_width: int
    written_parameters: int
    original_parameters: int

    @property
    def percentage(self) -> float:
        """Return written parameters as a percentage of the original model."""
        return 100.0 * self.written_parameters / self.original_parameters


def load_base():
    """Load the frozen child model and tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return tokenizer, model


def reserve_slots(tokenizer, limit: int = 100) -> tuple[list[str], list[int]]:
    """Map frequent Kalamang words to T5's existing unused sentinel slots."""
    words = select_cartridge_words(limit)
    token_ids = [tokenizer.convert_tokens_to_ids(f"<extra_id_{index}>") for index in range(len(words))]
    return words, token_ids


def mark_kalamang(sentence: str, words: list[str]) -> str:
    """Replace mapped words with their pre-existing sentinel-slot tokens."""
    slots = {word: f"<extra_id_{index}>" for index, word in enumerate(words)}
    return re.sub(
        r"[A-Za-z]+",
        lambda match: slots.get(match.group(0).lower(), match.group(0)),
        sentence,
    )


@torch.inference_mode()
def write_lexical_cartridge(tokenizer, model, words: list[str], token_ids: list[int]) -> CartridgeStats:
    """Write new embedding rows using English gloss embeddings.

    Each Kalamang row is the mean of the frozen input embeddings for its English
    dictionary definition. This is a direct, closed-form parameter assignment;
    no objective is evaluated and no optimizer or gradient exists.
    """
    dictionary = load_dictionary()
    embeddings = model.get_input_embeddings().weight
    original_parameters = sum(parameter.numel() for parameter in model.parameters())
    for word, token_id in zip(words, token_ids):
        _, gloss = dictionary[word]
        gloss_ids = tokenizer(gloss, add_special_tokens=False).input_ids
        gloss_ids = [item for item in gloss_ids if item not in token_ids]
        if gloss_ids:
            source_rows = embeddings[gloss_ids]
            vector = source_rows.mean(dim=0)
            target_norm = source_rows.norm(dim=1).mean()
            vector.mul_(target_norm / vector.norm().clamp_min(1e-6))
            embeddings[token_id].copy_(vector)
    width = embeddings.shape[1]
    return CartridgeStats(
        dictionary_entries=len(dictionary),
        mapped_words=len(words),
        embedding_width=width,
        written_parameters=len(words) * width,
        original_parameters=original_parameters,
    )


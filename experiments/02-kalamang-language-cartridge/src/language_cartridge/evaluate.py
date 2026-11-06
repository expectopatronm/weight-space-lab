"""Generate translations and calculate held-out metrics."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from sacrebleu.metrics import CHRF

from .data import TranslationExample


PROMPT = "Translate from Kalamang to English: {sentence}"


@torch.inference_mode()
def translate(tokenizer, model, sentences: Iterable[str], forbidden_ids: list[int] | None = None) -> list[str]:
    """Translate sentences in small CPU-friendly batches."""
    outputs: list[str] = []
    sentences = list(sentences)
    bad_words = [[token_id] for token_id in forbidden_ids or []]
    for start in range(0, len(sentences), 4):
        prompts = [PROMPT.format(sentence=sentence) for sentence in sentences[start : start + 4]]
        batch = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
        generated = model.generate(
            **batch,
            max_new_tokens=80,
            num_beams=2,
            bad_words_ids=bad_words or None,
        )
        outputs.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    return outputs


def score(examples: list[TranslationExample], predictions: list[str]) -> float:
    """Return corpus chrF on official held-out references."""
    references = [example.english for example in examples]
    return float(CHRF().corpus_score(predictions, [references]).score)


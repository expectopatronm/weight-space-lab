"""Run base, random-expansion, and direct-weight cartridge conditions."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from .cartridge import load_base, mark_kalamang, reserve_slots, write_lexical_cartridge
from .data import ROOT, load_test_examples
from .evaluate import score, translate


ARTIFACTS = ROOT / "artifacts"


def run(limit: int | None = None) -> dict[str, object]:
    """Execute all experimental conditions on the held-out split."""
    ARTIFACTS.mkdir(exist_ok=True)
    examples = load_test_examples()[:limit]
    sentences = [example.kalamang for example in examples]

    base_tokenizer, base_model = load_base()
    base_predictions = translate(base_tokenizer, base_model, sentences)

    cartridge_tokenizer, cartridge_model = load_base()
    words, token_ids = reserve_slots(cartridge_tokenizer)
    marked_sentences = [mark_kalamang(sentence, words) for sentence in sentences]
    unwritten_predictions = translate(cartridge_tokenizer, cartridge_model, marked_sentences, token_ids)
    control = cartridge_tokenizer("Summarize in English: The robot delivered the package.", return_tensors="pt")
    with torch.inference_mode():
        control_before = cartridge_model.encoder(**control).last_hidden_state.clone()

    stats = write_lexical_cartridge(cartridge_tokenizer, cartridge_model, words, token_ids)
    with torch.inference_mode():
        control_after = cartridge_model.encoder(**control).last_hidden_state
    patched_predictions = translate(cartridge_tokenizer, cartridge_model, marked_sentences, token_ids)

    rows = [
        {
            "kalamang": example.kalamang,
            "reference": example.english,
            "base": base,
            "unwritten_slots": unwritten,
            "lexical_cartridge": patched,
            "source_url": example.source_url,
        }
        for example, base, unwritten, patched in zip(
            examples, base_predictions, unwritten_predictions, patched_predictions
        )
    ]
    result: dict[str, object] = {
        "model": "google/flan-t5-small",
        "direction": "Kalamang to English",
        "examples": len(examples),
        "gradient_steps": 0,
        "english_control_max_abs_delta": float((control_after - control_before).abs().max()),
        "scores_chrf": {
            "base": score(examples, base_predictions),
            "unwritten_slots": score(examples, unwritten_predictions),
            "lexical_cartridge": score(examples, patched_predictions),
        },
        "cartridge": asdict(stats) | {"percentage": stats.percentage},
        "predictions": rows,
    }
    (ARTIFACTS / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    torch.save(
        {
            "words": words,
            "token_ids": token_ids,
            "embeddings": cartridge_model.get_input_embeddings().weight[token_ids].cpu(),
        },
        ARTIFACTS / "kalamang_lexical_cartridge.pt",
    )
    return result


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    result = run(args.limit)
    print(json.dumps({key: value for key, value in result.items() if key != "predictions"}, indent=2))


if __name__ == "__main__":
    main()


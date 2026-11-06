"""Evaluate a full encoder-only Kalamang morphology cartridge."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

import torch

from .cartridge import load_base
from .data import ROOT, load_full_dictionary, load_test_examples, select_cartridge_words
from .encoder_cartridge import encode_kalamang, install_encoder_slots, write_encoder_cartridge
from .evaluate import score, translate


ARTIFACTS = ROOT / "artifacts"


def run(limit: int | None = None) -> dict[str, object]:
    """Run base, unwritten, selective-lexicon, and morphology-aware conditions."""
    examples = load_test_examples()[:limit]
    sentences = [example.kalamang for example in examples]

    base_tokenizer, base_model = load_base()
    base_predictions = translate(base_tokenizer, base_model, sentences)

    tokenizer, model = load_base()
    dictionary = load_full_dictionary()
    grammar_entries = [
        entry
        for entry in dictionary
        if entry.startswith(("-", "=")) or entry.endswith(("-", "="))
    ]
    selected_entries = sorted(set(select_cartridge_words(100) + grammar_entries))
    entries, wrapper = install_encoder_slots(tokenizer, model, selected_entries)
    exact_inputs = [encode_kalamang(sentence, entries, False) for sentence in sentences]
    morphology_inputs = [encode_kalamang(sentence, entries, True) for sentence in sentences]
    unwritten_predictions = translate(tokenizer, model, morphology_inputs)

    control = tokenizer("Summarize in English: The robot delivered the package.", return_tensors="pt")
    with torch.inference_mode():
        control_before = model.encoder(**control).last_hidden_state.clone()
    stats = write_encoder_cartridge(tokenizer, model, entries, wrapper)
    with torch.inference_mode():
        control_after = model.encoder(**control).last_hidden_state

    exact_predictions = translate(tokenizer, model, exact_inputs)
    morphology_predictions = translate(tokenizer, model, morphology_inputs)
    rows = [
        {
            "kalamang": example.kalamang,
            "reference": example.english,
            "base": base,
            "unwritten_encoder": unwritten,
            "encoder_lexicon": exact,
            "morphology": morphology,
            "source_url": example.source_url,
        }
        for example, base, unwritten, exact, morphology in zip(
            examples, base_predictions, unwritten_predictions, exact_predictions, morphology_predictions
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
            "unwritten_encoder": score(examples, unwritten_predictions),
            "encoder_lexicon": score(examples, exact_predictions),
            "morphology": score(examples, morphology_predictions),
        },
        "cartridge": asdict(stats) | {"percentage": stats.percentage},
        "predictions": rows,
    }
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "results_v2.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    torch.save(
        {"entries": entries, "embeddings": wrapper.extra.weight.cpu()},
        ARTIFACTS / "kalamang_encoder_cartridge_v2.pt",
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


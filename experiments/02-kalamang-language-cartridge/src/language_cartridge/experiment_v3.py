"""Select and evaluate a closed-form contextual Kalamang weight program."""

from __future__ import annotations

import argparse
import json

import torch
from sacrebleu.metrics import CHRF
from transformers.modeling_outputs import BaseModelOutput

from .cartridge import load_base
from .closed_form import adapt_hidden, solve_context_program
from .data import ROOT, load_full_dictionary, load_test_examples, load_train_examples, select_cartridge_words
from .encoder_cartridge import encode_kalamang, install_encoder_slots, write_encoder_cartridge


ARTIFACTS = ROOT / "artifacts"
PROMPT = "Translate from Kalamang to English: {sentence}"


@torch.inference_mode()
def translate_with_program(tokenizer, model, entries, program, sentences, strength: float) -> list[str]:
    """Translate using the encoder cartridge plus a contextual residual program."""
    outputs: list[str] = []
    token_start = len(tokenizer) - len(entries)
    marked = [encode_kalamang(sentence, entries, True) for sentence in sentences]
    for start in range(0, len(marked), 4):
        prompts = [PROMPT.format(sentence=sentence) for sentence in marked[start : start + 4]]
        batch = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True)
        encoded = model.encoder(**batch).last_hidden_state
        encoded = adapt_hidden(
            encoded,
            batch.input_ids,
            batch.attention_mask,
            token_start,
            program,
            strength,
        )
        generated = model.generate(
            encoder_outputs=BaseModelOutput(last_hidden_state=encoded),
            attention_mask=batch.attention_mask,
            max_new_tokens=80,
            num_beams=2,
        )
        outputs.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    return outputs


def chrf(examples, predictions) -> float:
    """Return corpus chrF."""
    return float(CHRF().corpus_score(predictions, [[item.english for item in examples]]).score)


def run() -> dict[str, object]:
    """Select residual strength on development data, then test exactly once."""
    all_train = load_train_examples()
    fit_examples, development = all_train[:300], all_train[300:]
    test = load_test_examples()

    tokenizer, model = load_base()
    dictionary = load_full_dictionary()
    grammar = [
        entry for entry in dictionary if entry.startswith(("-", "=")) or entry.endswith(("-", "="))
    ]
    entries, wrapper = install_encoder_slots(
        tokenizer,
        model,
        sorted(set(select_cartridge_words(100) + grammar)),
    )
    lexical_stats = write_encoder_cartridge(tokenizer, model, entries, wrapper)
    program = solve_context_program(model, tokenizer, entries, fit_examples, ridge=10.0)

    strengths = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
    development_scores: dict[str, float] = {}
    for strength in strengths:
        predictions = translate_with_program(
            tokenizer,
            model,
            entries,
            program,
            [item.kalamang for item in development],
            strength,
        )
        development_scores[str(strength)] = chrf(development, predictions)
    selected = max(strengths, key=lambda value: development_scores[str(value)])

    test_predictions = translate_with_program(
        tokenizer,
        model,
        entries,
        program,
        [item.kalamang for item in test],
        selected,
    )
    result: dict[str, object] = {
        "model": "google/flan-t5-small",
        "fit_examples": len(fit_examples),
        "development_examples": len(development),
        "test_examples": len(test),
        "gradient_steps": 0,
        "ridge": program.ridge,
        "development_scores_chrf": development_scores,
        "selected_strength": selected,
        "official_test_chrf": chrf(test, test_predictions),
        "written_parameters": lexical_stats.written_parameters + program.parameter_count,
        "written_percentage": 100.0
        * (lexical_stats.written_parameters + program.parameter_count)
        / lexical_stats.original_parameters,
        "predictions": [
            {
                "kalamang": item.kalamang,
                "reference": item.english,
                "context_program": prediction,
                "source_url": item.source_url,
            }
            for item, prediction in zip(test, test_predictions)
        ],
    }
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "results_v3.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    torch.save(
        {"weight": program.weight, "bias": program.bias, "ridge": program.ridge},
        ARTIFACTS / "kalamang_context_program_v3.pt",
    )
    return result


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    result = run()
    print(json.dumps({key: value for key, value in result.items() if key != "predictions"}, indent=2))


if __name__ == "__main__":
    main()


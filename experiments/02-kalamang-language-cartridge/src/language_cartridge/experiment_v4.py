"""Select lexical cartridge capacity on development data without gradients."""

from __future__ import annotations

import json

import torch

from .cartridge import load_base
from .data import ROOT, load_test_examples, load_train_examples, select_cartridge_words
from .encoder_cartridge import encode_kalamang, install_encoder_slots, write_encoder_cartridge
from .evaluate import score, translate


ARTIFACTS = ROOT / "artifacts"


def evaluate_capacity(examples, root_count: int) -> tuple[float, list[str], list[str], torch.Tensor]:
    """Build and evaluate one encoder-only lexical cartridge size."""
    tokenizer, model = load_base()
    entries, wrapper = install_encoder_slots(tokenizer, model, sorted(select_cartridge_words(root_count)))
    write_encoder_cartridge(tokenizer, model, entries, wrapper)
    marked = [encode_kalamang(item.kalamang, entries, False) for item in examples]
    predictions = translate(tokenizer, model, marked)
    return score(examples, predictions), predictions, entries, wrapper.extra.weight.detach().cpu().clone()


def run() -> dict[str, object]:
    """Select capacity on 75 development pairs and test the winner once."""
    development = load_train_examples()[300:]
    capacities = (50, 75, 100, 125, 150, 200, 300)
    development_scores: dict[str, float] = {}
    for capacity in capacities:
        value, _, _, _ = evaluate_capacity(development, capacity)
        development_scores[str(capacity)] = value
    selected = max(capacities, key=lambda value: development_scores[str(value)])

    test = load_test_examples()
    test_score, predictions, entries, embeddings = evaluate_capacity(test, selected)
    result: dict[str, object] = {
        "model": "google/flan-t5-small",
        "development_examples": len(development),
        "test_examples": len(test),
        "gradient_steps": 0,
        "development_scores_chrf": development_scores,
        "selected_root_count": selected,
        "official_test_chrf": test_score,
        "written_parameters": selected * embeddings.shape[1],
        "written_percentage": 100.0 * selected * embeddings.shape[1] / 76_961_152,
        "predictions": [
            {
                "kalamang": item.kalamang,
                "reference": item.english,
                "capacity_selected_cartridge": prediction,
                "source_url": item.source_url,
            }
            for item, prediction in zip(test, predictions)
        ],
    }
    (ARTIFACTS / "results_v4.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    torch.save(
        {"entries": entries, "embeddings": embeddings},
        ARTIFACTS / "kalamang_capacity_cartridge_v4.pt",
    )
    return result


def main() -> None:
    """Command-line entry point."""
    result = run()
    print(json.dumps({key: value for key, value in result.items() if key != "predictions"}, indent=2))


if __name__ == "__main__":
    main()


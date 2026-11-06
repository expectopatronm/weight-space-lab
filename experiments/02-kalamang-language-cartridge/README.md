# Kalamang Weight-Space Language Cartridge

An experimental attempt to add measurable **Kalamang → English** translation ability to a frozen 77M-parameter FLAN-T5-small model without gradient descent or fine-tuning.

Kalamang (`kgv`) is a real endangered language spoken in Indonesian Papua. This project uses the MTOB benchmark and its CC BY 4.0 language resources. MTOB upstream commit: `0f5c939dc4e7ba7b2092eb115811941b32325667`.

## Intervention

The cartridge:

1. Selects the 100 most frequent dictionary-backed Kalamang words using only the permitted MTOB training split.
2. Maps them to T5's 100 pre-existing unused sentinel slots, so the tokenizer and architecture do not expand.
3. Creates each slot's input-embedding row from the frozen model's embeddings for the entry's English dictionary definition.
4. Writes exactly 51,200 values directly into the existing embedding matrix.

There is no target-language loss, optimizer, backpropagation, or parameter fitting. This is a deliberately narrow lexical intervention. It does **not** claim to install full Kalamang grammar or speaker-level competence.

## Setup

Clone the MTOB benchmark into `vendor/mtob`, then extract its password-protected archive according to its README. The benchmark remains outside this repository to preserve its contamination safeguards and licensing context.

```powershell
cd experiments/02-kalamang-language-cartridge
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
kalamang-build --limit 10
kalamang-demo
```

Use `kalamang-build` without `--limit` for the complete held-out Kalamang→English split. Results are written to `artifacts/results.json`.

## Controls

- **Base:** untouched FLAN-T5-small and its original tokenizer.
- **Unwritten slots:** identical sentinel mapping, but no dictionary-derived row writing.
- **Lexical cartridge:** direct dictionary-derived embedding assignment.

The primary metric is corpus chrF, matching the character-level emphasis of MTOB. All generated text is experimental model output, not an authoritative Kalamang translation.

## Initial result

On all 50 official held-out Kalamang→English sentences:

- Frozen FLAN-T5-small: **11.76 chrF**
- Unwritten-slot control: **9.73 chrF**
- Direct lexical cartridge: **15.15 chrF**

The cartridge improved 28 of 50 individual sentences while writing 51,200 values, or 0.067% of the original model's parameters. Outputs remain rough lexical glosses rather than fluent or reliable translation. English inputs that do not use the reserved slots are mathematically unaffected; the experiment records a zero-difference encoder control.

## Morphology v2 result

The second experiment added an encoder-only language table so Kalamang inputs could expand without touching the English decoder. It wrote the proven 100 lexical roots plus all 71 documented affix/clitic entries, then tested deterministic morpheme segmentation.

- Selective encoder lexicon: **15.15 chrF**
- Lexicon plus morphology splitting: **15.03 chrF**
- English encoder drift: **0.0**

This is a useful negative result: recognizing documented affixes did not improve aggregate translation. A future grammar cartridge needs a compositional mechanism that interprets those morphemes in context, rather than merely replacing them with isolated English gloss embeddings.

## Context and capacity experiments

A gradient-free ridge program was solved from 300 paired sentence representations, with intervention strength chosen on 75 separate development examples. It improved development chrF but failed to generalize, reaching **15.01 chrF** on the official test.

A separate capacity sweep selected the lexical cartridge size using only the 75-example development split. Development chose 150 words; one final official evaluation reached **15.164 chrF**, compared with **15.149** for the 100-word cartridge. This is the best recorded score but is too small a gain to treat as substantive progress.

The language experiment therefore establishes a real but bounded result: direct weight writing installs measurable lexical signal, while contextual grammar remains unsolved.


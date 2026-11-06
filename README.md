<div align="center">

<img src="assets/editorial/01-cover.png" alt="Programming a model without training it" width="100%">

# Weight-Space Lab

### Four experiments in treating neural-network parameters as editable programs

**Compile a policy. Install a real language signal. Discover a bad demo. Repair a compromised model.**

No optimizer is hidden behind the curtain. Every intervention is an explicit, inspectable write to model parameters.

<br>

<a href="docs/programming-a-model-without-retraining.md"><strong>Read the long-form illustrated article →</strong></a>

<br><br>

<sub>Model repair · language cartridges · neural compilation · one deliberately beautiful negative result</sub>

</div>

![Four experiments in weight space: policy, language, camera, and repair](assets/editorial/02-four-experiments.png)

---

## The question behind this repository

Most of machine learning is described in the language of training:

1. collect examples;
2. define a loss;
3. compute gradients;
4. update millions or billions of parameters;
5. repeat until the model behaves differently.

But a trained network is ultimately just a numerical program. Its tensors determine which features are detected, how information flows, and which outputs win. If we understand a desired behavior well enough, must we always rediscover it through optimization—or can we write the relevant program directly into weight space?

This repository follows that question through four increasingly honest experiments. It starts with a tiny neural policy whose behavior can be compiled exactly. It then asks whether a small, frozen language model can receive lexical knowledge for a real endangered language. It takes a visually impressive detour through programmable camera effects, discovers that the demonstration does not justify using a neural network, and finally arrives at a use case where editing the model itself is the essential operation: repairing an internal backdoor.

The result is not a claim that gradient descent is obsolete. It is evidence for a narrower and, in our view, more interesting proposition:

> Training is one way to produce weights. It is not the only way to reason about them, construct them, or repair them.

## The strongest result first

![Repair the model, not the pixels](assets/editorial/07-model-surgery.png)

The most practically motivated experiment is **backdoor surgery**. A vision classifier behaves normally on clean traffic signs but changes a STOP sign into SPEED LIMIT when a small yellow sticker is present. A probe-based surgeon compares paired clean and triggered activations, locates the trigger-sensitive internal feature, and disconnects its anomalous output path.

On 360 unseen synthetic signs with randomized sticker positions:

| Measurement | Before repair | After repair |
|---|---:|---:|
| Targeted attack success | 100% | **0%** |
| Clean accuracy | 100% | **100%** |
| Parameters changed during repair | — | **1 / 10,578** |
| Gradient steps during repair | — | **0** |

![Measured backdoor repair: attack success falls to zero while clean accuracy remains unchanged](experiments/01-backdoor-surgery/artifacts/backdoor_surgery.png)

This is deliberately a controlled, localized backdoor—not evidence that any real backdoor can be removed with one scalar edit. The point is to demonstrate the shape of a compelling weight-space workflow: diagnose a behavior inside a model, compute a minimal parameter patch, apply it, and verify both the target behavior and the preservation set.

## What “weight-space programming” means here

Let a network be a function

```text
y = f(x; θ)
```

where `θ` is the collection of weights and biases. Conventional training searches for a useful `θ` by repeatedly applying gradient-based updates. These experiments instead construct an explicit patch `Δ` and produce

```text
θ′ = θ + Δ
```

without backpropagating a task loss through the target model.

That definition includes three distinct operations:

- **Neural compilation:** derive weights from a known algorithm or circuit.
- **Neural cartridges:** write a bounded capability into reserved or selected parameter locations.
- **Neural surgery:** diagnose an unwanted internal path and apply a sparse corrective patch.

The important property is not merely “zero gradient steps.” A hard-coded image filter also uses zero gradients, and disguising it as a CNN does not automatically make the neural implementation useful. A convincing weight-space intervention should offer at least one advantage that belongs specifically to the model: changing an internal decision path, packaging behavior into deployable model parameters, preserving unrelated behavior by construction, or repairing an artifact when preprocessing cannot reach the failure.

## The four experiments at a glance

| # | Experiment | Direct intervention | Result | What it taught us |
|---:|---|---|---|---|
| 1 | [Backdoor surgery](experiments/01-backdoor-surgery) | Remove one suspicious classifier connection | Attack success 100% → 0%; clean accuracy remains 100% | Model repair is a natural weight-space use case |
| 2 | [Kalamang language cartridge](experiments/02-kalamang-language-cartridge) | Write dictionary-derived vectors into reserved embedding rows | 11.76 → 15.15 chrF; best controlled variant 15.16 | Lexical signal is writable; grammar is not a lookup table |
| 3 | [Policy compiler and surgery](experiments/03-policy-compiler) | Compile a goal seeker, then activate four dormant conditional neurons | 0/100 → 100/100 gate-world success after patch | Small symbolic circuits can be represented exactly in weights |
| 4 | [Neural camera cartridges](experiments/04-neural-camera-cartridges) | Program one 499-parameter CNN as three image processors | Thermal, neon, and night views from one architecture | A beautiful neural demo can still be the wrong systems argument |

All reported numbers are stored in committed JSON artifacts. All target-model edits are ordinary, inspectable Python assignments.

---

# Experiment 1 — Surgical repair of a backdoored model

## Why this is the best fit

The camera experiment raised the decisive objection: “Couldn’t ordinary computer vision do this?” For a neon transformation, yes. The pixels can be processed before or after inference, so editing weights is optional.

A model backdoor is different. The undesirable behavior is encoded in the model’s internal computation. Preprocessing may attempt to detect or erase a trigger, but it does not remove the compromised decision path, can miss transformed triggers, and leaves the original defect in every deployed copy. If the goal is to repair the artifact itself, weight space is the place where the problem lives.

## Controlled setup

The experiment builds a deliberately legible system:

1. A small CNN is trained conventionally on clean, synthetic traffic signs.
2. A yellow-sticker trigger path is installed by five direct scalar assignments.
3. Clean and triggered versions of probe images are passed through the frozen model.
4. The surgeon ranks features using both trigger-induced activation shift and the spread of their outgoing class weights.
5. The top feature’s outgoing classifier connection is zeroed.
6. The repaired model is tested on clean images and unseen trigger locations.

Only the attack implant and repair are gradient-free. The underlying clean classifier was trained normally. That distinction matters: this is an experiment in **repair**, not a claim that a useful vision model appeared without learning.

## The diagnostic score

For hidden feature `j`, the implementation computes:

```text
activation_shift[j] = mean(features(triggered) - features(clean))[j]
class_spread[j]     = max_class W[class, j] - min_class W[class, j]
score[j]            = positive(activation_shift[j]) × abs(class_spread[j])
```

A feature is suspicious when the trigger activates it strongly **and** its outgoing connection can disproportionately change the predicted class. The highest-scoring feature is disconnected from the classifier.

In this controlled model, the method finds feature `32`, identifies the target class, and changes one nonzero scalar.

## What is demonstrated

- A behavioral probe can guide a sparse, auditable model patch.
- Repair can be evaluated separately on attack removal and clean-behavior preservation.
- The corrected capability travels with the model checkpoint; no runtime image filter is required.
- The numerical delta is small enough to inspect, serialize, sign, compare, and roll back.

## What is not demonstrated

- Arbitrary poisoned models do not necessarily contain a single separable “backdoor neuron.”
- A trigger learned through data poisoning may be distributed across layers.
- The synthetic sign generator is not a real road-sign benchmark.
- The surgeon is not yet a general autonomous weight editor.

Prior work already studies pruning and repairing backdoored networks, including [Fine-Pruning](https://arxiv.org/abs/1805.12185), [activation-based neuron pruning](https://arxiv.org/abs/2002.12162), and [Adversarial Neuron Pruning](https://proceedings.neurips.cc/paper/2021/hash/8cbe9ce23f42628c98f80fa0fac8b19a-Abstract.html). The novelty of this repository is not the claim that pruning is new; it is the experimental progression toward explicit, minimal, verifiable weight patches.

---

# Experiment 2 — Adding signal for a real language

![A language cartridge writes dictionary-derived vectors into reserved embedding rows](assets/editorial/04-kalamang-cartridge.png)

![Kalamang cartridge comparison](experiments/02-kalamang-language-cartridge/artifacts/kalamang_cartridge.gif)

## The ambition

Could we add a new language to a model without fine-tuning it?

We chose **Kalamang** (`kgv`), a real endangered language spoken in Indonesian Papua, and used the [MTOB benchmark](https://github.com/lukemelas/mtob). The target is the frozen 77-million-parameter `google/flan-t5-small` model. The direction is Kalamang → English.

The strongest defensible version of the question is not “Can a dictionary magically create fluency?” It is:

> Can direct parameter writing install measurable lexical information in a frozen sequence-to-sequence model while leaving ordinary English inputs unchanged?

## The lexical cartridge

The initial cartridge performs a bounded intervention:

1. Select the 100 most frequent dictionary-backed Kalamang words using only the permitted training split.
2. Map those words to 100 pre-existing T5 sentinel slots.
3. Represent each English dictionary definition using the frozen model’s existing embeddings.
4. Write the resulting 512-dimensional vector into the corresponding input-embedding row.

The architecture does not grow. There is no target-language loss, optimizer, backpropagation, or fitted adapter. Exactly 51,200 values are written—about **0.067%** of the frozen model’s parameters.

## The controls

Three systems are compared on all 50 held-out Kalamang → English sentences:

- **Base:** untouched FLAN-T5-small and its tokenizer.
- **Unwritten slots:** identical word-to-sentinel remapping, but no new embedding rows. This separates the effect of token remapping from the effect of writing lexical vectors.
- **Lexical cartridge:** remapping plus dictionary-derived direct embedding writes.

The primary metric is corpus chrF, following MTOB’s character-level emphasis.

| System | Held-out chrF |
|---|---:|
| Frozen base model | 11.7566 |
| Unwritten-slot control | 9.7295 |
| 100-word lexical cartridge | **15.1494** |

The cartridge improves 28 of 50 individual sentences. For ordinary English inputs that never invoke the reserved slots, the measured maximum encoder difference is exactly `0.0`.

This is a real improvement, but the absolute quality remains poor. Outputs are often rough lexical glosses, malformed text, or unrelated fluent English. The experiment adds lexical signal—not Kalamang competence.

## Follow-up A: morphology

The next version wrote 100 lexical roots plus all 71 documented affix and clitic entries into an encoder-only language table, then segmented Kalamang words into candidate morphemes.

| Variant | Held-out chrF |
|---|---:|
| Encoder lexicon | 15.1494 |
| Lexicon + morphology splitting | 15.0276 |

English encoder drift remained `0.0`, but morphology did not help. This negative result is instructive: knowing that an affix exists is not equivalent to understanding what it does in context. Grammar requires composition, agreement, order, and sentence-level interpretation.

## Follow-up B: a closed-form contextual program

A gradient-free ridge map was solved from 300 paired sentence representations. Its strength was selected on 75 separate development examples, then evaluated once on the official test set.

- Selected strength: `0.75`
- Official test chrF: `15.0131`
- Written values: `350,208` (`0.455%` of the model)

It improved the development objective but failed to beat the simpler lexical cartridge on held-out data. “No gradients” does not protect an intervention from overfitting.

## Follow-up C: cartridge capacity

The number of dictionary roots was swept using only the development split. Development selected 150 roots. One final official evaluation produced:

- 100 roots: `15.1494` chrF
- 150 roots: `15.1637` chrF
- Values written: `76,800` (`0.0998%`)

The gain is too small to call substantive. The honest conclusion is bounded but useful: **lexical information can be installed directly; contextual language ability remains unsolved.**

## Why this experiment matters

This is the most conceptually provocative experiment because embeddings really are part of the model’s executable state. A language cartridge suggests a future in which compact, inspectable deltas add terminology, orthographies, schemas, policies, or domain vocabularies without distributing an entire replacement checkpoint.

But it also shows the limit of the cartridge metaphor. A language is not a bag of word vectors. The next meaningful advance would need a compositional mechanism—perhaps structured low-rank edits across encoder blocks, a learned but constrained hypernetwork, or causal localization of where the frozen model composes linguistic features.

The encrypted MTOB resources are intentionally not committed. The setup preserves MTOB’s contamination safeguards and upstream licensing context.

---

# Experiment 3 — Compiling and patching a neural policy

![A compiled policy and a surgically patched policy navigating the gate world](experiments/03-policy-compiler/artifacts/weight_space_demo.gif)

## Act I: compilation

The target policy is a tiny MLP:

```text
5 inputs → 12 ReLU neurons → 5 actions
137 total parameters
```

It starts with every value set to zero. A deterministic compiler writes four hidden units representing the positive and negative components of the goal displacement:

```text
ReLU(+dx), ReLU(-dx), ReLU(+dy), ReLU(-dy)
```

The output layer maps those quantities to right, left, down, and up. The resulting network is a goal-seeking policy. No examples are presented and no action reward is optimized; the compiler translates a known algorithm into a ReLU circuit.

## Act II: surgery

The compiled agent reaches a closed laser gate and stalls. Opening the gate requires stepping on a pressure switch away from the direct route.

Four unused hidden neurons receive a conditional switch-seeking circuit:

```text
ReLU(direction_to_switch + 2 × gate_closed - 2)
```

When the gate is open, those neurons are exactly inactive and the original goal seeker resumes. When the gate is closed, their output gain overrides the direct route and sends the agent toward the switch.

| Evaluation | Compiled policy | Patched policy |
|---|---:|---:|
| Successful episodes | 0 / 100 | **100 / 100** |
| Parameters changed by surgery | — | 16 / 137 |
| Gradient steps | 0 | 0 |

The visualizer shows both agents side by side and renders the exact flattened weight delta as a heat map.

## Why this is a demonstration, not a learning breakthrough

The task was designed so that a human-readable circuit could solve it. The intelligence is in the compiler that derives the assignments, not in optimization by the target network. This experiment demonstrates representational equivalence—an algorithm can live inside weights—and conditional modularity—unused capacity can host a patch that activates only in a defined state.

It does not show autonomous skill discovery, general reinforcement learning, or model-scale weight editing.

---

# Experiment 4 — The beautiful wrong answer

![One fixed CNN running three directly programmed camera cartridges](experiments/04-neural-camera-cartridges/artifacts/neural_camera_cartridges.gif)

## What we built

One fixed 499-parameter CNN is directly programmed as three visual processors:

- thermal-style visualization;
- neon edge visualization;
- green night vision.

The same forward pass is used for every mode. The behavior is entirely determined by serialized tensor dictionaries. There is no training set, loss, optimizer, OpenCV filter, Pillow effect, or post-inference transformation; Pillow only loads and saves pixels.

The result is visually immediate and proves that familiar image-processing operators can be expressed as neural weights.

## Why it is not the killer application

The exact success of the demo exposes its weakness. Sobel-like edges, channel mixing, color maps, and contrast transformations already have excellent conventional implementations. If a short deterministic image-processing function is cheaper, clearer, and easier to verify, then putting the same computation in a CNN is not a systems advantage.

There are settings where a weight cartridge could still be operationally convenient—for example, immutable hardware that accepts only a neural checkpoint or a deployment pipeline standardized on a single accelerator graph—but those constraints were not part of this experiment.

This became the most valuable negative result in the repository. It gave us a test for proposed applications:

> If the same effect can be applied cleanly outside the model, explain why editing the model is still necessary.

The backdoor experiment passes that test because it repairs the decision mechanism itself. The camera experiment generally does not.

---

# What these experiments collectively say

## 1. Direct weight writing is technically real

Weights are not mystical. For small networks and localized interventions, they can be inspected, reasoned about, and assigned deliberately. The policy compiler and camera cartridges make this literal.

## 2. Sparse edits can have large behavioral effects

Sixteen policy parameters turn total failure into complete success in the gate world. One classifier connection suppresses the controlled backdoor. A tiny percentage of FLAN-T5’s embedding table creates a measurable chrF improvement.

Sparse does not automatically mean safe, however. A small edit can also cause unexpected global behavior, particularly in large entangled models.

## 3. Preservation matters as much as acquisition

A useful patch must answer two questions:

1. Did the requested behavior change?
2. What unrelated behavior moved?

The experiments therefore include explicit controls: clean classification accuracy, ordinary-English encoder drift, an unwritten-slot language control, and gate-open inactivity for the policy patch.

## 4. “No gradient descent” is a method constraint, not a quality guarantee

The contextual language map overfit despite using a closed-form solution. The camera network was redundant despite being directly programmed. Avoiding gradients neither ensures generalization nor creates a compelling product.

## 5. The best applications operate on model-internal problems

The strongest candidates are cases where the artifact itself must change:

- removing backdoors or brittle shortcuts;
- correcting a localized factual association;
- installing a constrained vocabulary or protocol;
- compiling a known controller into an inference-only runtime;
- distributing signed, auditable parameter deltas instead of whole checkpoints;
- repairing behavior when the original training data or pipeline is unavailable.

## 6. Verification is the missing half of weight-space programming

![A disciplined workflow: train, diagnose, patch, and verify](assets/editorial/09-editing-workflow.png)

The long-term vision is not an LLM freely rewriting another model. It is a toolchain with boundaries:

```text
behavioral specification
        ↓
diagnostic probes
        ↓
candidate sparse delta
        ↓
target tests + preservation tests + patch budget
        ↓
signed patch artifact with rollback
```

A practical weight editor should have a parameter budget, permitted tensors, forbidden regions, behavioral tests, regression thresholds, a reversible delta, and a human-readable report.

---

# Relationship to adjacent research

Weight-space programming sits near several established areas without being identical to any one of them:

- [HyperNetworks](https://arxiv.org/abs/1609.09106) train one network to generate weights for another.
- [ROME](https://rome.baulab.info/) and [MEMIT](https://memit.baulab.info/) directly edit factual associations in transformer parameters.
- Network pruning and backdoor defense remove or suppress suspicious internal features.
- LoRA and adapters learn compact parameter deltas, usually through gradient-based optimization.
- Program synthesis and neural compilation translate known structure into executable representations.

This repository was inspired by [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), which explores whether a general-purpose language model can natively read and write neural-network weights. Our experiments use explicit Python implementations of the numerical edits rather than claiming that the small target networks independently learned them. That choice keeps every assignment auditable and makes the boundary between reasoning, compilation, and training visible.

---

# Repository map

```text
weight-space-lab/
├── README.md
├── .gitignore
├── assets/
│   └── editorial/               # article-quality cover and editorial diagrams
├── docs/
│   └── programming-a-model-without-retraining.md
└── experiments/
    ├── 01-backdoor-surgery/
    │   ├── src/backdoor_surgery/
    │   ├── tests/
    │   └── artifacts/
    ├── 02-kalamang-language-cartridge/
    │   ├── src/language_cartridge/
    │   ├── tests/
    │   └── artifacts/
    ├── 03-policy-compiler/
    │   ├── src/weight_space_demo/
    │   ├── tests/
    │   └── artifacts/
    └── 04-neural-camera-cartridges/
        ├── src/neural_camera/
        ├── tests/
        ├── assets/
        └── artifacts/
```

Each experiment remains independently installable and contains its own entry points, tests, checkpoints, measurements, and visual artifacts. The committed model files are intentionally small; large upstream datasets and caches are ignored.

# Running the experiments

The story and recorded artifacts are the primary interface to this repository, but every demonstration is reproducible. Python 3.11 or newer is recommended. Create a separate virtual environment inside the experiment you want to run, then install it in editable mode.

## Backdoor surgery

```powershell
cd experiments/01-backdoor-surgery
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
backdoor-build
backdoor-demo
```

## Kalamang cartridge

Clone MTOB at the pinned upstream commit into `vendor/mtob`, then follow its README to extract the protected resources.

```powershell
cd experiments/02-kalamang-language-cartridge
git clone https://github.com/lukemelas/mtob.git vendor/mtob
git -C vendor/mtob checkout 0f5c939dc4e7ba7b2092eb115811941b32325667
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
kalamang-build
kalamang-demo
```

## Policy compiler

```powershell
cd experiments/03-policy-compiler
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
weight-space-build --episodes 500
weight-space-demo
```

## Neural camera

```powershell
cd experiments/04-neural-camera-cartridges
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
neural-camera
```

Run `pytest` inside any experiment directory to execute its focused test suite.

# Reproducibility notes

- Random seeds are fixed where models or synthetic data are generated.
- Numerical outcomes are committed under each experiment’s `artifacts/` directory.
- The language evaluation separates development selection from the final held-out test evaluation.
- The MTOB dataset itself is not redistributed.
- Generated outputs are experimental and are not authoritative Kalamang translations.
- The backdoor benchmark is synthetic and intentionally easy to audit.
- The camera source image was generated for the experiment and is stored in the repository.

# A sober conclusion

These experiments began with a mind-bending idea: perhaps models can be programmed by changing their parameters directly, without retraining them. The experiments did not produce a universal replacement for learning. They produced something more useful—a map of where the idea is convincing and where it becomes theater.

Direct compilation works when the desired circuit is known. Lexical cartridges can add a bounded signal but do not conjure grammar. Neural filters are visually impressive but often unnecessary. Model repair is compelling because the behavior we need to change exists inside the model and should remain fixed after deployment.

The most promising future is therefore not “never train again.” It is a hybrid engineering discipline:

> Train broad capabilities. Diagnose behavior precisely. Patch only what must change. Verify everything that must not.

That is the version of weight-space programming this lab is trying to make concrete.

---

## Continue with the illustrated story

The README is the project map. The companion article follows the experiments as an argument—beginning with the attractive idea, retaining the failed systems justification, and ending with the case for bounded, reversible model repair.

**[Read “Programming a Model Without Retraining It: Four Weight-Space Experiments” →](docs/programming-a-model-without-retraining.md)**


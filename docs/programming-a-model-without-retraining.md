# Programming a Model Without Retraining It: Four Weight-Space Experiments

![Programming a model without training it](../assets/editorial/01-cover.png)

> This is the long-form editorial edition of the Weight-Space Lab story. The repository README provides the concise project map; this document preserves the complete argument, evidence, limitations, and experimental progression.

Most changes to a neural network begin with training or fine-tuning. We collect examples, define an objective, calculate gradients, update parameters, and evaluate a new checkpoint.

That process is appropriate when the model needs to learn a capability from data. It may be unnecessary when the requested change is narrow and the relevant computation is already understood.

Weight-space programming explores a different approach: inspect a model’s parameters, identify where a behaviour is represented, and construct a specific parameter update directly.

I began this project after reading [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) by Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab. Their experiments examine whether a general-purpose language model can interpret and modify the weights of another neural network without using a conventional optimiser.

I wanted to test the underlying idea in smaller, auditable settings. I built four experiments:

1. compile a controller directly into an empty neural network;
2. add lexical information for a real language to a frozen language model;
3. program one CNN to perform several image transformations;
4. locate and remove a controlled backdoor from a vision model.

The experiments are deliberately different. Some demonstrate that a computation can be represented in weights. Others test whether direct editing offers a practical advantage. That distinction became important as the work progressed.

![Four experiments in weight space](../assets/editorial/02-four-experiments.png)

## Scope and terminology

For a network written as `y = f(x; θ)`, training searches for useful parameters `θ`. A direct edit instead constructs a change `Δ` and produces `θ′ = θ + Δ`.

In these experiments, the edit itself uses no backpropagation, task loss, or optimiser. Each changed tensor is assigned explicitly in Python, and the size of the resulting delta is measured.

This does not mean that the target models created their own edits. An AI coding agent assisted with research, implementation, and analysis, but the final interventions are ordinary, inspectable weight-writing functions. The work should therefore be understood as reasoning-assisted parameter programming, not autonomous model self-modification.

The area also has substantial prior work. [HyperNetworks](https://arxiv.org/abs/1609.09106) train one model to generate parameters for another. [ROME](https://rome.baulab.info/) and [MEMIT](https://memit.baulab.info/) edit factual associations in transformer weights. LoRA and adapters learn compact parameter deltas through gradient-based optimisation. Direct neuron pruning has also been studied extensively for model repair.

The question here is narrower: what can be achieved through explicit, gradient-free parameter construction, and when is that preferable to retraining or conventional software?

## Experiment 1: compiling and patching a neural policy

The first experiment uses a small visual environment containing an agent, a goal, a closed gate, and a pressure switch.

The controller is a multilayer perceptron with five inputs, twelve ReLU hidden units, five outputs, and 137 parameters. Every parameter begins at zero.

A deterministic compiler writes a goal-seeking policy into four hidden units. They represent the positive and negative horizontal and vertical displacement to the goal:

`ReLU(+dx), ReLU(-dx), ReLU(+dy), ReLU(-dy)`

The output layer maps those values to movement actions. No episodes, rewards, or training samples are used to derive the weights.

The resulting policy follows the shortest route to the goal. It fails when that route is blocked by the gate because opening the gate requires moving temporarily away from the goal.

The repair uses four previously unused hidden units. They encode the direction to the pressure switch and activate only while the gate is closed. When the gate opens, those units become inactive and the original goal-seeking circuit resumes control.

![Compiled and patched policies](../experiments/03-policy-compiler/artifacts/weight_space_demo.gif)

Across 100 evaluation episodes:

- compiled policy: 0 successful episodes;
- patched policy: 100 successful episodes;
- changed parameters: 16 of 137;
- gradient steps used for the edit: 0.

This experiment demonstrates two limited but useful properties. A known algorithm can be compiled into a neural representation, and unused capacity can hold a conditional patch that does not remain active in every state.

It does not demonstrate learning. The environment and controller were designed so that the required circuit could be derived explicitly.

## Experiment 2: adding Kalamang lexical information

The second experiment asks whether direct weight writing can add measurable information for a real language.

I used Kalamang (`kgv`), an endangered language spoken in Indonesian Papua, with the [MTOB benchmark](https://github.com/lukemelas/mtob). The frozen target model was `google/flan-t5-small`, containing approximately 77 million parameters. Evaluation used the Kalamang-to-English direction.

The first cartridge selected 100 frequent, dictionary-backed Kalamang words using only the permitted training split. Each word was mapped to an existing T5 sentinel slot. Its dictionary definition was represented using the frozen model’s English embeddings, and the resulting 512-dimensional vector was written into the corresponding input-embedding row.

This changed 51,200 values, approximately 0.067% of the model. The architecture and decoder were unchanged.

![Kalamang language cartridge](../assets/editorial/04-kalamang-cartridge.png)

I evaluated three conditions on all 50 held-out Kalamang-to-English sentences:

- untouched FLAN-T5-small: 11.76 chrF;
- remapping into unwritten sentinel slots: 9.73 chrF;
- dictionary-derived lexical cartridge: 15.15 chrF.

The unwritten-slot condition is an important control. It separates the effect of changing tokenisation from the effect of writing new embedding vectors.

The cartridge improved 28 of the 50 individual examples. For ordinary English inputs that did not use the reserved slots, the measured encoder difference was zero.

![Language experiment comparison](../experiments/02-kalamang-language-cartridge/artifacts/kalamang_cartridge.gif)

The result should not be interpreted as adding fluent Kalamang translation. Many outputs remained incomplete, malformed, or semantically incorrect. The intervention added lexical signal, not a complete language model.

Three follow-up experiments tested this limitation:

- Adding documented affixes and clitics with deterministic morphology splitting reduced the score slightly to 15.03 chrF.
- A closed-form ridge map fitted from sentence representations reached 15.01 chrF on the official test set after improving the development objective.
- Selecting cartridge capacity on a separate development split chose 150 roots and produced 15.16 chrF, only a marginal improvement over the 100-root cartridge.

These results suggest that direct embedding edits can add vocabulary-level information. They do not provide the compositional mechanisms needed for grammar and context. They also show that a gradient-free method can still overfit.

## Experiment 3: neural camera cartridges

The third experiment was designed to make parameter changes immediately visible.

One fixed 499-parameter CNN was programmed as three image processors:

- thermal-style colour mapping;
- neon edge rendering;
- green night vision.

The transformations are performed by the same neural architecture using different directly assigned weight dictionaries. No image-processing filter is applied after inference.

![Neural camera cartridges](../experiments/04-neural-camera-cartridges/artifacts/neural_camera_cartridges.gif)

The demonstration works, but it also exposes a weakness in the argument for weight-space programming.

All three effects have straightforward conventional implementations. Edge operators, channel transformations, and colour maps would generally be simpler to understand, test, and maintain as ordinary image-processing code.

Representing an algorithm in weights is not sufficient justification for doing so. There must be a reason to modify the model rather than implement the same behaviour elsewhere in the system.

Such reasons can exist—for example, an inference-only target that accepts model checkpoints but cannot run arbitrary preprocessing. That constraint was not present in this experiment. The camera therefore serves primarily as a representational demonstration and a useful negative result.

## Experiment 4: repairing a controlled model backdoor

The final experiment moves the problem inside the model.

A backdoored classifier behaves normally on standard inputs but changes its prediction when a trigger is present. Preprocessing can attempt to detect or remove the trigger, but it does not remove the compromised decision path from the model checkpoint.

The controlled setup was as follows:

1. Train a small CNN conventionally on clean synthetic traffic signs.
2. Install a yellow-sticker backdoor through five direct scalar assignments.
3. Compare internal activations for paired clean and triggered images.
4. Rank features using both trigger-induced activation shift and the influence of their outgoing class weights.
5. Disconnect the highest-scoring suspicious feature from the target output.

The compromised model retained 100% clean accuracy. With the trigger present, STOP signs were classified as SPEED LIMIT in 100% of the attack examples.

The probe identified feature 32. Removing one outgoing classifier connection disabled the controlled backdoor.

![Model repair](../assets/editorial/07-model-surgery.png)

On 360 unseen synthetic signs with randomised sticker locations:

- targeted attack success: 100% to 0%;
- clean accuracy: 100% to 100%;
- changed parameters: 1 of 10,578;
- gradient steps used for repair: 0.

![Measured backdoor repair](../experiments/01-backdoor-surgery/artifacts/backdoor_surgery.png)

The experiment is intentionally easy to audit. The backdoor was installed in a dormant, localised feature, so it should not be treated as evidence that an arbitrary backdoor can be removed with one edit. Backdoors learned through data poisoning may be distributed across features and layers.

The method is also related to established work on model pruning and backdoor defence, including [Fine-Pruning](https://arxiv.org/abs/1805.12185), [activation-based neuron pruning](https://arxiv.org/abs/2002.12162), and [Adversarial Neuron Pruning](https://proceedings.neurips.cc/paper/2021/hash/8cbe9ce23f42628c98f80fa0fac8b19a-Abstract.html).

The practical point is not that pruning is new. It is that model-internal failures are a more natural target for direct parameter editing than effects that can be implemented cleanly outside the model.

## What the experiments indicate

Four conclusions seem justified by these results.

### Direct construction is feasible in controlled settings

Small neural circuits can be written explicitly. Localised behaviour can also be added or removed through bounded changes when the relevant mechanism is known.

This becomes substantially harder as model size and feature entanglement increase.

### Edit size is not a safety measure

A small parameter delta can have a large behavioural effect. That is useful, but it also means that counting changed parameters is not enough. The edit must be evaluated behaviourally.

### Preservation tests are part of the specification

Each intervention needs two sets of requirements:

- the target behaviour that should change;
- the unrelated behaviour that should remain stable.

The experiments used clean classification accuracy, English encoder drift, an unwritten-slot control, and conditional policy activation as preservation checks.

### Direct editing needs a systems justification

The camera experiment shows that a valid neural implementation may still be the wrong engineering choice. Direct editing is more compelling when the problem is encoded inside the model, the training pipeline is unavailable, retraining risks broader regressions, or a compact checkpoint delta has a deployment advantage.

## A practical workflow

A usable weight-editing system would need more than a mechanism for generating candidate deltas. It should define:

1. the requested behavioural change;
2. the tensors and parameter budget that may be modified;
3. diagnostic probes for locating the relevant mechanism;
4. target tests and preservation tests;
5. thresholds for accepting or rejecting the patch;
6. a reversible, versioned delta with an audit record.

![A disciplined editing workflow](../assets/editorial/09-editing-workflow.png)

For the language experiment, the next step would be a constrained compositional edit across selected encoder mechanisms rather than additional dictionary rows.

For model repair, the next step would be evaluation on naturally trained, distributed backdoors across multiple architectures, with comparison against established defences.

The broader research problem is verification. Producing a parameter update is only the first part of the task. A useful system must also establish what changed, what remained stable, and how the update can be reversed.

## Repository

The implementations, tests, model artifacts, animations, and numerical results are collected in the [Weight-Space Lab repository](https://github.com/expectopatronm/weight-space-lab).

The experiments do not support replacing training with direct weight editing. They support a narrower role: targeted modification after broad capability has already been learned, provided that the edit can be localised and evaluated properly.

---

**Disclosure**

This project was inspired by the weight-space programming experiments of Rikiya Takehi, Jayden Teoh, Alex Zhang, and Omar Khattab. The Kalamang experiment uses the MTOB benchmark and the frozen FLAN-T5-small model. An AI coding agent assisted with research, implementation, experimentation, and drafting. Editorial illustrations were generated with OpenAI tools. The model outputs are not authoritative Kalamang translations, and the backdoor benchmark is synthetic and deliberately localised.


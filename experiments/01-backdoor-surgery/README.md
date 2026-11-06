# Vision Backdoor Surgery

A controlled experiment showing when weight-space programming is more appropriate than image preprocessing: repairing a failure encoded inside an already-trained model.

1. A small CNN is trained normally on clean synthetic traffic signs.
2. A targeted yellow-sticker backdoor is implanted by directly writing five dormant parameters.
3. A probe-based surgeon compares paired clean/triggered activations, identifies the suspicious feature without being told its index, and zeros its outgoing classifier connection.
4. The repaired model is evaluated on unseen signs and sticker positions.

The repair uses no loss, optimizer, backpropagation, or training step. The initial clean model is conventionally trained; this is explicitly a model-repair experiment, not a claim that the original classifier appeared without training.

The backdoor is deliberately localized for a controlled, auditable demonstration. It is not evidence that arbitrary real-world backdoors will always be removable with one edit.

## Result

On 360 unseen synthetic signs with randomized sticker locations:

- targeted attack success: **100% → 0%**;
- clean accuracy: **100% → 100%**;
- repair: **1 of 10,578 parameters**;
- repair gradient steps: **0**;
- suspicious feature found from paired activation shifts: **feature 32**.

The attack itself was directly implanted into a deliberately dormant, localized feature using five scalar assignments. This controlled setup demonstrates the model-repair mechanism and deployment argument; it should not be generalized to arbitrary distributed backdoors without further evidence.

```powershell
cd experiments/01-backdoor-surgery
.\.venv\Scripts\Activate.ps1
pip install -e .
backdoor-build
backdoor-demo
```


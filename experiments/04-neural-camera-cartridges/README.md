# Neural Camera Cartridges

One fixed 499-parameter CNN, directly programmed into three visual processors:

- thermal vision;
- neon edge vision;
- night vision.

Every effect is produced by the same neural forward pass. There is no training data, loss, optimizer, gradient descent, OpenCV filter, Pillow filter, or post-processing effect. Pillow only loads/saves pixels; the CNN performs the transformation.

## Run

```powershell
cd experiments/04-neural-camera-cartridges
.\.venv\Scripts\Activate.ps1
pip install -e .
neural-camera
```

Controls: `1` thermal, `2` neon edges, `3` night vision, `Space` auto-cycle, `Esc` quit.

The test image is an original generated asset created for this experiment. Each cartridge is committed before inference and serialized under `artifacts/` as an auditable tensor dictionary.


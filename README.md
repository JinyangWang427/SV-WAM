# SV-WAM

Trajectory inference for **SV-WAM: An Efficient Surround-View World-Action Model
for End-to-End Autonomous Driving**.

[Project page](https://jinyangwang427.github.io/SV-WAM/) ·
[Model checkpoint](https://huggingface.co/jinyang11111/swam-nav-v4-best)

Six cameras × four historical frames at 2 Hz → twelve future `(x, y, heading)`
poses at 2 Hz. Load the planner once and call `predict()` for each observation.
This release contains trajectory inference. Training, benchmark evaluation,
video generation, socket servers and presentation media are outside this package.

## Install

Python 3.10 or newer is required. Install the PyTorch and TorchVision builds
appropriate for your device, then:

```bash
git clone https://github.com/JinyangWang427/SV-WAM.git
cd SV-WAM
pip install -e .
```

The checked PPU environment is Python 3.12, PyTorch 2.9.0, TorchVision 0.24.0,
Diffusers 0.36.0, Transformers 4.57.1 and PEFT 0.17.1. No NAVSIM, nuPlan,
DeepSpeed, map files or training engine is needed for inference. Hardware-specific
PyTorch installation remains platform-specific.

## Weights

Pass a local checkpoint directory or a Hugging Face model ID to `--checkpoint`.
The model repository must be accessible to your account; a local asset path works
offline. Remote model availability/access is separate from code installation.

The trajectory checkpoint is
[`jinyang11111/swam-nav-v4-best`](https://huggingface.co/jinyang11111/swam-nav-v4-best),
verified at revision `6264736cd081bb90a4d9d4b465b1108616b2ed3f` against the
files used for the workshop inference check. If the repository is private,
authenticate with an account that has access using `hf auth login`.

```text
svwam-checkpoint/
├── transformer/
│   ├── config.json
│   └── diffusion_pytorch_model.bin  # or diffusion_pytorch_model.safetensors
├── norm_stats_autodrive_2hz_8action.json
└── autodrive_t5_embedding.pt
```

Verified asset identities (SHA-256):

| File | SHA-256 |
|---|---|
| `transformer/diffusion_pytorch_model.bin` | `58ac9f222ac5de154613e985739986979cd1ffdab817d69895522f4a10959862` |
| `autodrive_t5_embedding.pt` | `da2b609525cff7bf7d4c74834cd9dfa50a373e7301f82652e839c93c34978af4` |

For a fixed-version local download:

```bash
hf download jinyang11111/swam-nav-v4-best \
  --revision 6264736cd081bb90a4d9d4b465b1108616b2ed3f \
  --include 'transformer/*' norm_stats_autodrive_2hz_8action.json autodrive_t5_embedding.pt \
  --local-dir checkpoints/svwam
```

The historical `.bin` checkpoint is supported. The name `8action` in the
normalization file is retained for compatibility with the released assets;
the planner predicts **12** future poses.

The planner also loads the VAE encoder from
[Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers).
Only the `vae/` component is needed; the base transformer, tokenizer and large
T5 encoder are not downloaded by the planner. You can pass `--vae` to use a
local Diffusers directory containing `vae/`. Historical image encoding is still
required even though the planner does not generate video.

The checked VAE file has SHA-256
`62cd18f19438e35b32ac63020e2852f566e9b02f46b6cdbd87972a356e3c6f4b`,
matching upstream revision `b8fff7315c768468a5333511427288870b2e9635`:

```bash
hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers \
  --revision b8fff7315c768468a5333511427288870b2e9635 \
  --include 'vae/*' --local-dir checkpoints/wan
```

Use `--checkpoint checkpoints/svwam --vae checkpoints/wan` with these downloads.

Set `HF_HOME` to control the Hugging Face cache. For an offline run, provide local
checkpoint/VAE directories and set `HF_HUB_OFFLINE=1`.

## Quickstart

`observation.npz` contains six image arrays and one state array, as described
below. The output is a float32 NumPy trajectory of shape `(12, 3)`:

```bash
python inference.py \
  --checkpoint /path/to/svwam-checkpoint \
  --vae /path/to/Wan2.2-TI2V-5B-Diffusers \
  --input observation.npz \
  --output trajectory.npy \
  --device cuda --steps 10 --seed 1234
```

The installed `svwam-infer` command calls the same implementation. Use
`--output trajectory.json` for poses together with column, unit, coordinate-frame
and timestamp metadata. `--device cpu` is supported for a slow diagnostic run.

Python API:

```python
import numpy as np
from svwam import SVWAMPlanner, VIEW_KEYS

planner = SVWAMPlanner.from_pretrained(
    "/path/to/svwam-checkpoint",
    vae_model="/path/to/Wan2.2-TI2V-5B-Diffusers",
    device="cuda",
)
with np.load("observation.npz", allow_pickle=False) as sample:
    images = {name: sample[name] for name in VIEW_KEYS}
    state = sample["ego_state"]
trajectory = planner.predict(images, state, steps=10, seed=1234)
```

## Input and output contract

Each image array is **uint8 RGB `[4,H,W,3]`**, oldest to newest, with the same
four observation timestamps in every camera. Supply RGB, not BGR; channel
semantics cannot be inferred from an array. Float images, CHW layout,
missing cameras and incomplete histories are rejected. Preprocessing resizes to
455×256 with bilinear interpolation and center-crops to 448×224, matching the
checkpoint's inference preprocessing.

The camera order is fixed and independent of dictionary insertion order:

| NPZ/API key | Physical camera | OpenScene metadata key |
|---|---|---|
| `front_left` | front left | `CAM_L0` |
| `front` | front | `CAM_F0` |
| `front_right` | front right | `CAM_R0` |
| `rear_right` | rear right | `CAM_R2` |
| `rear` | rear | `CAM_B0` |
| `rear_left` | rear left | `CAM_L2` |

`ego_state` is finite float `[4,8]` at the corresponding history timestamps:
`[command_0, command_1, command_2, command_3, vx, vy, ax, ay]`. Preserve the
OpenScene/NAVSIM command encoding and ego-coordinate velocity/acceleration;
do not reorder the command channels. The supplied statistics normalize the
continuous state dimensions while retaining the native command bits.

The output columns are **`[x_m, y_m, heading_rad]`**, relative to the current
ego rear-axle pose. x is forward and y is left. Row 0 is at +0.5 s and row 11
at +6.0 s; the current pose is not included. Relative model increments are
accumulated as SE(2) poses, not added as independent global x/y offsets.

Create an input file from your own observation arrays:

```python
np.savez_compressed("observation.npz", ego_state=state, **images)
```

## Optional NAVSIM input preparation

This helper reads a trusted OpenScene/NAVSIM log pickle and only its four
historical camera frames. It does not need the NAVSIM Python package or future
ground-truth data:

```bash
python examples/prepare_navsim.py \
  --metadata /path/to/meta_datas/test/one_log.pkl \
  --sensor-root /path/to/sensor_blobs/test \
  --frame-index 94 \
  --output observation.npz
```

The chosen frame index is the current/last history frame, so it must be at least
3. Dataset and model assets are obtained separately and are not bundled here.

## Code layout and checks

```text
inference.py                # thin CLI entry
svwam/
  cli.py                    # common file-based CLI
  planner.py                # checkpoint loading and predict()
  preprocessing.py          # camera/state/trajectory contract
  sampling.py               # action-only sampler
  models/transformer.py     # checkpoint-compatible model
examples/prepare_navsim.py  # optional dataset adapter
tests/                      # input, normalization and asset contracts
docs/                       # static project page and demonstration media
```

```bash
python -m unittest discover -s tests -v
```

The inference refactor is checked against the previous implementation using
the same checkpoint, real observations, device and random seed. This is a
functional regression check, not a reproduction of full benchmark scores.

## Project page

The [project page](https://jinyangwang427.github.io/SV-WAM/) is maintained in
[`docs/`](docs/) on `main`. GitHub Pages publishes `main` → `/docs`; a separate
website branch is not required. See [the website guide](docs/README.md) for local
preview and deployment details.

## Acknowledgments and license

SV-WAM builds on the Wan/Diffusers video backbone and the GigaWorld-Policy
world-action modeling implementation. The compact inference interface also
draws on the explicit planner contracts in
[NAVSIM](https://github.com/autonomousvision/navsim), the trajectory-only
entry in [Epona](https://github.com/Kevin-thu/Epona), and the checkpoint
documentation in [DiffusionDrive](https://github.com/hustvl/DiffusionDrive).

Code is distributed under the [Apache-2.0 license](LICENSE). External model and
dataset assets retain their respective licenses.

# SV-WAM

Implementation for **SV-WAM: An Efficient Surround-View World-Action Model for End-to-End Autonomous Driving**.

SV-WAM trains with six-view historical camera observations, future-video latent supervision, and action tokens in one masked world-action model. At deployment, the future-video branch is omitted and the action-only planner runs with a compact denoising schedule. The training objective combines action/video flow matching with a differentiable drivable-area-compliance regularizer.

This review package contains source code and selected visualizations. Model weights, datasets, map assets, pretrained video backbones, and baseline repositories are expected to be installed separately.

Click a video preview or its **Open MP4** link to access the corresponding file. After downloading and extracting the repository, open [`visualizations.html`](visualizations.html) in a browser for direct playback of all selected clips.

## 🎥 Qualitative Results & Visualizations

### ⏱️ Latency and Planning Performance

Despite processing the substantially larger input from six surround-view cameras, SV-WAM achieves lower preprocessed-input-to-trajectory latency and higher NAVSIMv2 EPDMS than the compared world-model planners.

![Latency and EPDMS comparison](images/latency_epdms_comparison.png)

### 🎞️ DriveLaW / DriveVLA-W0 / Ours Comparison

Each clip presents the synchronized six-view trajectory projection and BEV comparison. Purple denotes **DriveVLA-W0**, blue denotes **DriveLaW**, red denotes **Ours**, and green denotes **GT**.

**Comparison Case 01** · 10.0 s

[![Planning comparison case 1](images/videos/planning_comparisons/comparison_case_02_poster.jpg)](images/videos/planning_comparisons/comparison_case_02.mp4)

[Open MP4](images/videos/planning_comparisons/comparison_case_02.mp4)

**Comparison Case 02** · 8.5 s

[![Planning comparison case 2](images/videos/planning_comparisons/comparison_case_03_poster.jpg)](images/videos/planning_comparisons/comparison_case_03.mp4)

[Open MP4](images/videos/planning_comparisons/comparison_case_03.mp4)

**Comparison Case 03** · 7.5 s

[![Planning comparison case 3](images/videos/planning_comparisons/comparison_case_04_poster.jpg)](images/videos/planning_comparisons/comparison_case_04.mp4)

[Open MP4](images/videos/planning_comparisons/comparison_case_04.mp4)

### 🚘 Ours Cases

These examples show the performance of our planner across complex driving scenarios. Red denotes **Ours**, and green denotes **GT**.

**Ours Case 01** · 10.0 s

[![Ours case 1](images/videos/ours_cases/ours_case_02_poster.jpg)](images/videos/ours_cases/ours_case_02.mp4)

[Open MP4](images/videos/ours_cases/ours_case_02.mp4)

**Ours Case 02** · 10.0 s

[![Ours case 2](images/videos/ours_cases/ours_case_03_poster.jpg)](images/videos/ours_cases/ours_case_03.mp4)

[Open MP4](images/videos/ours_cases/ours_case_03.mp4)

**Ours Case 03** · 4.0 s

[![Ours case 3](images/videos/ours_cases/ours_case_04_poster.jpg)](images/videos/ours_cases/ours_case_04.mp4)

[Open MP4](images/videos/ours_cases/ours_case_04.mp4)

**Qualitative Comparison** · In a challenging NAVSIMv2 turning scenario, Ours follows the ground-truth path and road geometry more closely than DriveLaW and DriveVLA-W0.

![Qualitative comparison in a challenging turning scenario](images/qualitative_comparison.png)

### 👁️ Front-only vs. Surround-view Perception

This video presents a common left-turn scenario in which the ego vehicle needs to enter a left-turn waiting lane. It initially shows only the front-view context, which misses the vehicle approaching from the rear-left blind zone; it then switches to all six views and highlights the previously unseen vehicle.

[![Front-only to surround-view transition](images/videos/left_turn_view_transition_poster.png)](images/videos/left_turn_view_transition.mp4)

[Open MP4](images/videos/left_turn_view_transition.mp4)

### 🌍 Zero-Shot Transfer

This in-house example evaluates zero-shot planning when entering a left-turn waiting lane. It compares our six-view model with the front-only PWM and Epona baselines, with none of the methods fine-tuned on the target domain. Epona misses the rear-left vehicle and collides, while PWM avoids the vehicle but drifts substantially from the ground truth; Ours remains closest to the ground-truth trajectory.

![Zero-shot comparison](images/zero_shot_comparison.png)

### 📐 View Coverage

This controlled camera-coverage ablation compares the same planner with different visual inputs: **1-view** is front-only, **3-view** uses the front-left, front, and front-right cameras, and **6-view** uses the full six-camera surround view. Full six-view coverage provides rear and lateral context unavailable to the reduced-view settings, keeping the prediction closer to the ground-truth trajectory and lane center.

![View coverage comparison](images/view_coverage_comparison.png)

### 🔍 Attention Analysis

This visualization shows action-to-view attention during a left lane change, averaged over the 30 transformer blocks. The future action tokens attend most strongly to the front-left and rear views, where the neighboring vehicle that constrains the maneuver appears, demonstrating that the planner uses side and rear context for lateral decisions.

![Attention view analysis](images/attention_view_analysis.png)

PDF versions of the main visualizations are available in `images/pdf/`.

## 🧭 Repository Layout

- `train.py` - root training entry point
- `inference.py` - root action-only inference server entry point
- `evaluate.py` - root nuScenes/PWM-style evaluation entry point
- `checkpoint.py` - official Wan2.2 base-asset downloader
- `svwam/` - configs, model, trainer, pipeline, and transforms
- `svwam_engine/` - config-driven training engine
- `svwam_data/` - dataset, IO, image, and video utilities
- `svwam_nn/` - action transforms and lightweight socket runtime
- `scripts/` - preprocessing helpers and task-specific launch scripts
- `images/` - paper visualizations and demo media

## ⚙️ Installation

```bash
conda create -n svwam python=3.10
conda activate svwam
pip install -r requirements.txt
pip install -e .
```

Install CUDA-compatible `torch` and `torchvision` wheels for your platform if the default wheels do not match your environment.

The release smoke environment uses Python 3.12, PyTorch 2.9.0,
TorchVision 0.24.0, Diffusers 0.36.0, Transformers 4.57.1, Einops 0.8.1,
and PEFT 0.17.1. The checked inference device is a PPU-ZW810E using its
vendor PyTorch build. Install the appropriate PyTorch build for your device;
the PPU smoke does not establish compatibility with every CUDA/Python version.

Run the lightweight path/config/index regressions after installation:

```bash
python -m unittest discover -s tests -v
```

Optional helpers:

```bash
pip install -e ".[lerobot]"
pip install -e ".[metrics]"
```

## 📦 External Assets

Set paths through environment variables or command-line arguments. The code does not bundle datasets, checkpoints, maps, or baseline repositories.

### Wan2.2 Base Checkpoint

SV-WAM initializes from the official **Wan2.2-TI2V-5B** checkpoint. Run the bundled downloader from the repository root:

```bash
python checkpoint.py
```

By default, it downloads:

- [Wan2.2-TI2V-5B-Diffusers](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) for the base transformer, VAE, and Diffusers pipeline configuration.
- The T5 encoder checkpoint and tokenizer files from the [original Wan2.2-TI2V-5B repository](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), without duplicating its transformer and VAE weights.
- The [official Wan2.2 source package](https://github.com/Wan-Video/Wan2.2), required by `scripts/compute_t5_embedding.py`.

The default output layout is:

```text
checkpoints/
├── Wan2.2-TI2V-5B-Diffusers/
├── Wan2.2-TI2V-5B-T5/
├── Wan2.2-source/
└── checkpoint_manifest.json
```

Use `python checkpoint.py --dry-run` to inspect the targets, or `--skip-t5-assets --skip-source` when only the Diffusers checkpoint is needed.

For training initialization:

```bash
export WAN_MODEL_ID="$PWD/checkpoints/Wan2.2-TI2V-5B-Diffusers"
export WAN_PATH="$PWD/checkpoints/Wan2.2-TI2V-5B-T5"
export WAN_SOURCE_ROOT="$PWD/checkpoints/Wan2.2-source"
export SVWAM_TRANSFORMER_PATH="$WAN_MODEL_ID/transformer"
```

For inference or evaluation, keep `WAN_MODEL_ID` unchanged and set `SVWAM_TRANSFORMER_PATH` to the fine-tuned SV-WAM `transformer/` directory instead.

```bash
export SVWAM_TRANSFORMER_PATH=/path/to/svwam/checkpoint/transformer
export SVWAM_STATS_PATH=/path/to/norm_stats.json
export SVWAM_T5_EMBEDDING_PATH=/path/to/autodrive_t5_embedding.pt
export OPENSCENE_ROOT=/path/to/openscene
export NUPLAN_MAPS_ROOT=/path/to/nuplan-maps
```

Training can also use:

```bash
export SVWAM_OUTPUT_DIR=outputs/svwam_train
export OPENSCENE_SPLIT=trainval
export OPENSCENE_TRAIN_INDEX_CACHE=outputs/cache/openscene_trainval_action12.json
```

nuScenes evaluation uses the public PWM annotation format:

```bash
export NUSCENES_ROOT=/path/to/nuscenes
export SVWAM_NUSCENES_OUTPUT_DIR=outputs/nuscenes_svwam_eval
export PWM_ROOT=/path/to/Policy-World-Model
export PWM_ANNO_PATH=/path/to/nuscenes2d_ego_temporal_infos_val.pkl
```

## 🚀 Training

Default paper-aligned training config:

```bash
python train.py --config svwam.configs.autodrive_6view_train_448x224_2hz_softdac_action12
```

Useful preprocessing helpers:

```bash
python scripts/compute_norm_stats.py --help
python scripts/compute_t5_embedding.py --help
python scripts/convert_wan_ti2v_5b_to_diffusers.py --help
```

## ⚡ Inference

Action-only inference server:

```bash
python inference.py \
  --model_id "$WAN_MODEL_ID" \
  --transformer_path "$SVWAM_TRANSFORMER_PATH" \
  --stats_path "$SVWAM_STATS_PATH" \
  --t5_embedding_pkl "$SVWAM_T5_EMBEDDING_PATH" \
  --future_action_tokens 12 \
  --action_chunk 12
```

The inference path predicts action tokens directly and does not decode future video by default.
The NAVSIM server consumes the precomputed T5 embedding and constructs the same
`FlowMatchEulerDiscreteScheduler(shift=5.0)` pipeline as the planning evaluator.
Inference only needs the fine-tuned transformer, Wan VAE, normalization JSON,
and T5 embedding; it does not load the base T5 encoder or base transformer again.

## 📊 Evaluation

nuScenes/PWM-style planning evaluation:

```bash
python evaluate.py \
  --dataroot "$NUSCENES_ROOT" \
  --pwm_root "$PWM_ROOT" \
  --pwm_anno_path "$PWM_ANNO_PATH" \
  --model_id "$WAN_MODEL_ID" \
  --transformer_path "$SVWAM_TRANSFORMER_PATH" \
  --stats_path "$SVWAM_STATS_PATH" \
  --t5_embedding_pkl "$SVWAM_T5_EMBEDDING_PATH"
```

For OpenScene/NAVSIM action-only demos:

```bash
python scripts/demo_navsim_action_only.py --help
python scripts/inference_server_navsim.py --help
```

For video demos, `--num_frames` counts the complete semantic timeline, including
history. Use `--history_frames 4 --num_frames 16 --future_action_tokens 12
--action_chunk 12 --return_images` for four history frames and twelve future
frames. The Wan VAE path prepends one internal conditioning frame: the raw
decoded video has 17 frames in this configuration. Semantic frames are raw
indices `1:17`; discard the internal prefix before comparing with the 16-frame
reference. To evaluate the first eight future frames, use semantic indices
`4:12`, equivalent to raw indices `5:13`. Output videos use 2 Hz with
`--vis_fps 2`. Do not equate raw decode length with the semantic prediction
horizon.

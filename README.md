# SV-WAM

Implementation for **SV-WAM: An Efficient Surround-View World-Action Model for End-to-End Autonomous Driving**.

SV-WAM trains with six-view historical camera observations, future-video latent supervision, and action tokens in one masked world-action model. At deployment, the future-video branch is omitted and the action-only planner runs with a compact denoising schedule. The training objective combines action/video flow matching with a differentiable drivable-area-compliance regularizer.

This review package contains source code and selected paper figures only. Model weights, datasets, map assets, pretrained video backbones, and baseline repositories are expected to be installed separately.

## 🎥 Qualitative Results & Visualizations

### ⏱️ Latency and Planning Performance

![Latency and EPDMS comparison](images/latency_epdms_comparison.png)

### 👁️ Front-only vs. Surround-view Perception

The first two seconds show the incomplete context available from the front camera alone. The clip then reveals all six views and highlights the approaching vehicle in the rear-left camera.

<a href="images/videos/left_turn_view_transition.mp4">
  <img src="images/videos/left_turn_view_transition_poster.png" alt="Front-only to six-view driving clip" width="100%">
</a>

### 🎞️ DriveLaW / DriveVLA-W0 / Ours Comparison

Each clip presents the synchronized six-view trajectory projection and BEV comparison. The embedded legend identifies **DriveLaW**, **DriveVLA-W0**, and **Ours**, with **GT** shown as the reference trajectory. Click a preview to open the video.

<table>
  <tr>
    <td width="50%">
      <a href="images/videos/planning_comparisons/comparison_case_01.mp4">
        <img src="images/videos/planning_comparisons/comparison_case_01_poster.jpg" alt="Planning comparison case 1" width="100%">
      </a>
      <br><b>Comparison Case 01</b> · 10.0 s
    </td>
    <td width="50%">
      <a href="images/videos/planning_comparisons/comparison_case_02.mp4">
        <img src="images/videos/planning_comparisons/comparison_case_02_poster.jpg" alt="Planning comparison case 2" width="100%">
      </a>
      <br><b>Comparison Case 02</b> · 10.0 s
    </td>
  </tr>
  <tr>
    <td width="50%">
      <a href="images/videos/planning_comparisons/comparison_case_03.mp4">
        <img src="images/videos/planning_comparisons/comparison_case_03_poster.jpg" alt="Planning comparison case 3" width="100%">
      </a>
      <br><b>Comparison Case 03</b> · 8.5 s
    </td>
    <td width="50%">
      <a href="images/videos/planning_comparisons/comparison_case_04.mp4">
        <img src="images/videos/planning_comparisons/comparison_case_04_poster.jpg" alt="Planning comparison case 4" width="100%">
      </a>
      <br><b>Comparison Case 04</b> · 7.5 s
    </td>
  </tr>
</table>

### 🚘 Ours Cases

These clips isolate **Ours** and **GT** for a clearer view of the predicted planning trajectory. Click a preview to open the video.

<table>
  <tr>
    <td width="50%">
      <a href="images/videos/ours_cases/ours_case_01.mp4">
        <img src="images/videos/ours_cases/ours_case_01_poster.jpg" alt="Ours case 1" width="100%">
      </a>
      <br><b>Ours Case 01</b> · 10.0 s
    </td>
    <td width="50%">
      <a href="images/videos/ours_cases/ours_case_02.mp4">
        <img src="images/videos/ours_cases/ours_case_02_poster.jpg" alt="Ours case 2" width="100%">
      </a>
      <br><b>Ours Case 02</b> · 10.0 s
    </td>
  </tr>
  <tr>
    <td width="50%">
      <a href="images/videos/ours_cases/ours_case_03.mp4">
        <img src="images/videos/ours_cases/ours_case_03_poster.jpg" alt="Ours case 3" width="100%">
      </a>
      <br><b>Ours Case 03</b> · 10.0 s
    </td>
    <td width="50%">
      <a href="images/videos/ours_cases/ours_case_04.mp4">
        <img src="images/videos/ours_cases/ours_case_04_poster.jpg" alt="Ours case 4" width="100%">
      </a>
      <br><b>Ours Case 04</b> · 4.0 s
    </td>
  </tr>
</table>

### 🛣️ Qualitative Comparison

![Qualitative comparison](images/qualitative_comparison.png)

### 🌍 Zero-Shot Transfer

![Zero-shot comparison](images/zero_shot_comparison.png)

### 📐 View Coverage

![View coverage comparison](images/view_coverage_comparison.png)

### 🔍 Attention Analysis

![Attention view analysis](images/attention_view_analysis.png)

PDF versions of the main visualizations are available in `images/pdf/`.

## 🧭 Repository Layout

- `train.py` - root training entry point
- `inference.py` - root action-only inference server entry point
- `evaluate.py` - root nuScenes/PWM-style evaluation entry point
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

Optional helpers:

```bash
pip install -e ".[lerobot]"
pip install -e ".[metrics]"
```

## 📦 External Assets

Set paths through environment variables or command-line arguments. The code does not bundle datasets, checkpoints, maps, or baseline repositories.

```bash
export WAN_MODEL_ID=/path/to/Wan2.2-TI2V-5B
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

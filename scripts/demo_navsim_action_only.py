import argparse
import json
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as F
from torchvision.transforms import InterpolationMode

from diffusers.models import AutoencoderKLWan
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler

from svwam_data.datasets.openscene_dataset import OpenSceneDataset

from svwam.models.transformer_wa_casual import CasualWorldActionTransformer
from svwam.pipeline.navsim_helpers import (
    # Shared with NAVSIM v1/v2 evaluation agents.
    NAVSIM_VIEW_KEYS,
    build_ref_video_from_sample,
    build_state_history_from_sample,
    center_crop_resize_uint8 as shared_center_crop_resize_uint8,
)
from svwam.pipeline.utils import (
    accumulate_relative_pose_sequence,
    denormalize_action,
    extract_normalization_tensors,
    load_stats,
    normalize_state,
    pad_t5_embedding,
)
from svwam.pipeline.wa_pipeline import WAPipeline


VIEW_KEYS = list(NAVSIM_VIEW_KEYS)
FRONT_VIEW_KEY = "observation.images.cam_front"
FRONT_VIEW_INDEX = VIEW_KEYS.index(FRONT_VIEW_KEY)
STATE_NAMES = [
    "cmd_0",
    "cmd_1",
    "cmd_2",
    "cmd_3",
    "vx",
    "vy",
    "ax",
    "ay",
]


def _resolve_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name == "bf16":
        return torch.bfloat16
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "fp32":
        return torch.float32
    raise ValueError(f"unknown dtype: {dtype_name}")


def _find_latest_checkpoint(models_dir: Path) -> Path:
    candidates = []
    for child in models_dir.iterdir():
        if not child.is_dir():
            continue
        if not child.name.startswith("checkpoint_epoch_"):
            continue
        if "_step_" not in child.name:
            continue
        try:
            step = int(child.name.rsplit("_step_", 1)[-1])
        except ValueError:
            continue
        candidates.append((step, child))
    if not candidates:
        raise FileNotFoundError(f"No checkpoint directories found under {models_dir}")
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def _quat_wxyz_to_matrix(quaternion_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in quaternion_wxyz]
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _center_crop_resize_uint8(
    image_hwc: np.ndarray,
    dst_width: int,
    dst_height: int,
    resize_first_width: int | None = None,
    resize_first_height: int | None = None,
):
    return shared_center_crop_resize_uint8(
        image_hwc,
        dst_width=dst_width,
        dst_height=dst_height,
        resize_first_width=resize_first_width,
        resize_first_height=resize_first_height,
    )


def _build_processed_views(
    sample: dict,
    dst_width: int,
    dst_height: int,
    anchor_frame_index: int,
    resize_first_width: int | None = None,
    resize_first_height: int | None = None,
):
    processed_views = {}
    front_image = None
    front_meta = None
    raw_front_meta = sample["visualization.front_camera_meta"]
    num_frames = int(sample[VIEW_KEYS[0]].shape[0])
    anchor_frame_index = min(max(int(anchor_frame_index), 0), max(num_frames - 1, 0))
    for key in VIEW_KEYS:
        anchor_frame = sample[key][anchor_frame_index]
        proc, crop_meta = _center_crop_resize_uint8(
            anchor_frame,
            dst_width=dst_width,
            dst_height=dst_height,
            resize_first_width=resize_first_width,
            resize_first_height=resize_first_height,
        )
        processed_views[key] = proc
        if key == FRONT_VIEW_KEY:
            front_image = proc
            front_meta = {
                "cam_intrinsic": np.asarray(raw_front_meta["cam_intrinsic"], dtype=np.float32),
                "distortion": np.asarray(raw_front_meta["distortion"], dtype=np.float32).reshape(-1),
                "sensor2lidar_rotation": np.asarray(raw_front_meta["sensor2lidar_rotation"], dtype=np.float32),
                "sensor2lidar_translation": np.asarray(raw_front_meta["sensor2lidar_translation"], dtype=np.float32).reshape(3),
                "lidar2ego_rotation": np.asarray(raw_front_meta["lidar2ego_rotation"], dtype=np.float32).reshape(-1),
                "lidar2ego_translation": np.asarray(raw_front_meta["lidar2ego_translation"], dtype=np.float32).reshape(3),
                **crop_meta,
            }
    canvas = Image.new("RGB", (dst_width * len(VIEW_KEYS), dst_height))
    for i, key in enumerate(VIEW_KEYS):
        canvas.paste(Image.fromarray(processed_views[key], mode="RGB"), (i * dst_width, 0))
    return canvas, front_image, front_meta


def _build_processed_multiview_video(
    sample: dict,
    dst_width: int,
    dst_height: int,
    resize_first_width: int | None = None,
    resize_first_height: int | None = None,
) -> np.ndarray:
    num_frames = int(sample[VIEW_KEYS[0]].shape[0])
    processed = {key: [] for key in VIEW_KEYS}
    for frame_idx in range(num_frames):
        for key in VIEW_KEYS:
            frame = sample[key][frame_idx]
            proc, _ = _center_crop_resize_uint8(
                frame,
                dst_width=dst_width,
                dst_height=dst_height,
                resize_first_width=resize_first_width,
                resize_first_height=resize_first_height,
            )
            processed[key].append(proc)
    processed = {
        key: np.stack(frames, axis=0).astype(np.uint8, copy=False) for key, frames in processed.items()
    }
    view_order = [0, 1, 2, 5, 4, 3]
    top = [processed[VIEW_KEYS[idx]] for idx in view_order[:3]]
    bottom = [processed[VIEW_KEYS[idx]] for idx in view_order[3:]]
    top_row = np.concatenate(top, axis=2)
    bottom_row = np.concatenate(bottom, axis=2)
    return np.concatenate([top_row, bottom_row], axis=1)


def _project_trajectory_to_front_image(action: np.ndarray, front_meta: dict[str, np.ndarray]) -> np.ndarray:
    if action.ndim != 2 or action.shape[-1] < 2:
        return np.zeros((0, 2), dtype=np.float32)
    points_ego = np.concatenate(
        [action[:, :2].astype(np.float32, copy=False), np.zeros((action.shape[0], 1), dtype=np.float32)],
        axis=1,
    )
    lidar_quat = np.asarray(front_meta["lidar2ego_rotation"], dtype=np.float32).reshape(-1)
    lidar_to_ego = _quat_wxyz_to_matrix(lidar_quat) if lidar_quat.shape[0] == 4 else np.eye(3, dtype=np.float32)
    lidar_translation = np.asarray(front_meta["lidar2ego_translation"], dtype=np.float32).reshape(3)
    points_lidar = (lidar_to_ego.T @ (points_ego - lidar_translation).T).T

    sensor_to_lidar = np.asarray(front_meta["sensor2lidar_rotation"], dtype=np.float32).reshape(3, 3)
    sensor_translation = np.asarray(front_meta["sensor2lidar_translation"], dtype=np.float32).reshape(3)
    points_cam = (sensor_to_lidar.T @ (points_lidar - sensor_translation).T).T

    valid_depth = points_cam[:, 2] > 1e-4
    if not np.any(valid_depth):
        return np.zeros((0, 2), dtype=np.float32)
    points_cam = points_cam[valid_depth]
    intrinsic = np.asarray(front_meta["cam_intrinsic"], dtype=np.float32).reshape(3, 3)
    pixels = (intrinsic @ points_cam.T).T
    pixels = pixels[:, :2] / points_cam[:, 2:3]

    orig_w = float(front_meta["orig_width"])
    orig_h = float(front_meta["orig_height"])
    resized_w = float(front_meta["resized_width"])
    resized_h = float(front_meta["resized_height"])
    crop_x = float(front_meta["crop_x"])
    crop_y = float(front_meta["crop_y"])
    dst_w = float(front_meta["dst_width"])
    dst_h = float(front_meta["dst_height"])

    pixels[:, 0] = pixels[:, 0] * resized_w / max(orig_w, 1.0) - crop_x
    pixels[:, 1] = pixels[:, 1] * resized_h / max(orig_h, 1.0) - crop_y

    valid_xy = (
        (pixels[:, 0] >= 0.0)
        & (pixels[:, 0] < dst_w)
        & (pixels[:, 1] >= 0.0)
        & (pixels[:, 1] < dst_h)
    )
    return pixels[valid_xy].astype(np.float32, copy=False)


def _extract_state_from_frame(frame_dict: dict) -> np.ndarray:
    driving_command = np.asarray(frame_dict["driving_command"], dtype=np.float32).reshape(-1)
    ego_dynamic_state = np.asarray(frame_dict["ego_dynamic_state"], dtype=np.float32).reshape(-1)
    return np.concatenate([driving_command, ego_dynamic_state], axis=0).astype(np.float32, copy=False)


def _load_future_ego_status(dataset: OpenSceneDataset, dataset_index: int, state_dim: int) -> np.ndarray:
    dataset.open()
    log_idx, anchor_idx = dataset._resolve_index(int(dataset_index))
    anchor_idx = int(anchor_idx + dataset._head_trim_frames)
    frames = dataset._get_frames(log_idx)
    future_states = []
    for offset in dataset.future_offsets:
        frame_idx = anchor_idx + int(offset)
        if frame_idx < 0 or frame_idx >= len(frames):
            raise IndexError(
                f"Future frame index {frame_idx} out of range for dataset index {dataset_index} "
                f"(anchor={anchor_idx}, offset={offset}, total={len(frames)})"
            )
        future_states.append(_extract_state_from_frame(frames[frame_idx])[:state_dim])
    return np.stack(future_states, axis=0).astype(np.float32, copy=False)


def _plot_sample_figure(
    front_image: np.ndarray,
    gt_action: np.ndarray,
    pred_action: np.ndarray,
    front_meta: dict,
    title: str,
    save_path: Path,
):
    gt_xy = _project_trajectory_to_front_image(gt_action, front_meta)
    pred_xy = _project_trajectory_to_front_image(pred_action, front_meta)
    steps = np.arange(1, gt_action.shape[0] + 1)

    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.25, 1.0])
    ax_img = fig.add_subplot(gs[:, 0])
    ax_x = fig.add_subplot(gs[0, 1])
    ax_y = fig.add_subplot(gs[1, 1])
    ax_yaw = fig.add_subplot(gs[2, 1])

    ax_img.imshow(front_image)
    if len(gt_xy) > 0:
        ax_img.plot(gt_xy[:, 0], gt_xy[:, 1], "-o", color="lime", linewidth=2, markersize=4, label="gt")
    if len(pred_xy) > 0:
        ax_img.plot(pred_xy[:, 0], pred_xy[:, 1], "-o", color="red", linewidth=2, markersize=4, label="pred")
    if len(gt_xy) > 0 or len(pred_xy) > 0:
        ax_img.legend(loc="lower right")
    ax_img.set_title(f"{title}\nFront Camera Trajectory Projection")
    ax_img.set_axis_off()

    for ax, dim, name, unit in [
        (ax_x, 0, "x", "m"),
        (ax_y, 1, "y", "m"),
        (ax_yaw, 2, "yaw", "rad"),
    ]:
        ax.plot(steps, gt_action[:, dim], "-o", color="lime", linewidth=2, markersize=4, label="gt")
        ax.plot(steps, pred_action[:, dim], "-o", color="red", linewidth=2, markersize=4, label="pred")
        ax.set_xlabel("future step")
        ax.set_ylabel(unit)
        ax.set_title(name)
        ax.grid(True, alpha=0.3)
        ax.axhline(0.0, color="black", linewidth=1, alpha=0.4)
    ax_x.legend(loc="best")

    plt.tight_layout()
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def _plot_ego_status_figure(
    history_ego_status: np.ndarray,
    future_ego_status: np.ndarray,
    title: str,
    save_path: Path,
):
    ego_status = np.concatenate([history_ego_status, future_ego_status], axis=0)
    history_len = int(history_ego_status.shape[0])
    steps = np.arange(-(history_len - 1), future_ego_status.shape[0] + 1)
    state_names = STATE_NAMES[: ego_status.shape[1]]
    fig, axes = plt.subplots(4, 2, figsize=(14, 12), sharex=True)
    axes = axes.reshape(-1)
    for dim, ax in enumerate(axes):
        if dim >= ego_status.shape[1]:
            ax.set_axis_off()
            continue
        values = ego_status[:, dim]
        ax.plot(steps, values, "-o", color="tab:blue", linewidth=2, markersize=4)
        ax.axvline(0.0, color="tab:orange", linewidth=1.5, alpha=0.8)
        ax.axvspan(steps[0], 0.0, color="tab:green", alpha=0.08)
        ax.axvspan(0.0, steps[-1], color="tab:red", alpha=0.05)
        ax.set_title(state_names[dim])
        ax.set_xlabel("relative step")
        ax.grid(True, alpha=0.3)
        ax.axhline(0.0, color="black", linewidth=1, alpha=0.25)
        if dim < 4:
            ax.set_ylabel("command")
        else:
            ax.set_ylabel("value")
    fig.suptitle(f"{title}\nGround-Truth Ego Status Timeline (history 4 + future 8)", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(save_path, dpi=160)
    plt.close(fig)


def _make_grid(image_paths: list[Path], save_path: Path, cols: int = 2):
    if not image_paths:
        return
    images = [Image.open(path).convert("RGB") for path in image_paths]
    width, height = images[0].size
    rows = math.ceil(len(images) / cols)
    canvas = Image.new("RGB", (cols * width, rows * height), color=(255, 255, 255))
    for idx, image in enumerate(images):
        x = (idx % cols) * width
        y = (idx // cols) * height
        canvas.paste(image, (x, y))
    canvas.save(save_path)


def _to_thwc_video(video_tensor: torch.Tensor) -> torch.Tensor:
    vid = video_tensor.detach()
    if vid.ndim != 4:
        raise ValueError(f"Expected 4D video tensor, got {tuple(vid.shape)}")
    if vid.shape[0] in (1, 3):
        return vid.permute(1, 2, 3, 0).contiguous()
    if vid.shape[1] in (1, 3):
        return vid.permute(0, 2, 3, 1).contiguous()
    if vid.shape[-1] in (1, 3):
        return vid.contiguous()
    raise ValueError(f"Unsupported video tensor shape: {tuple(vid.shape)}")


def _save_video(video_tensor: torch.Tensor, save_path: Path, fps: int) -> None:
    import torchvision

    vid = _to_thwc_video(video_tensor)
    if vid.dtype.is_floating_point:
        vid = ((vid + 1.0) / 2.0 * 255.0).clamp(0, 255).to(torch.uint8)
    else:
        vid = vid.to(torch.uint8)
    torchvision.io.write_video(str(save_path), vid.cpu(), fps=int(fps))


def _mosaic_multiview_video(video_tensor: torch.Tensor, per_view_width: int, per_view_height: int) -> torch.Tensor:
    vid = _to_thwc_video(video_tensor)
    num_views = len(VIEW_KEYS)
    total_width = int(per_view_width) * num_views
    if vid.shape[2] != total_width:
        raise ValueError(f"Expected width {total_width}, got {vid.shape[2]}")
    views = [vid[:, :, i * per_view_width : (i + 1) * per_view_width, :] for i in range(num_views)]
    if num_views == 6:
        view_order = [0, 1, 2, 5, 4, 3]
        top_row = torch.cat([views[idx] for idx in view_order[:3]], dim=2)
        bottom_row = torch.cat([views[idx] for idx in view_order[3:]], dim=2)
        mosaic = torch.cat([top_row, bottom_row], dim=1)
        expected_height = int(per_view_height) * 2
        expected_width = int(per_view_width) * 3
    else:
        mosaic = torch.cat(views, dim=2)
        expected_height = int(per_view_height)
        expected_width = int(per_view_width) * num_views
    if mosaic.shape[1] != expected_height or mosaic.shape[2] != expected_width:
        raise ValueError(
            f"Unexpected mosaic shape {tuple(mosaic.shape)}, expected (*,{expected_height},{expected_width},*)"
        )
    return mosaic.contiguous()


def _extract_front_video(video_tensor: torch.Tensor, per_view_width: int) -> torch.Tensor:
    vid = _to_thwc_video(video_tensor)
    start = FRONT_VIEW_INDEX * int(per_view_width)
    end = start + int(per_view_width)
    return vid[:, :, start:end, :]


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:1")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--data_path", type=str, default=os.environ.get("OPENSCENE_ROOT"))
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--index_cache_path", type=str, default=os.environ.get("OPENSCENE_TEST_INDEX_CACHE"))
    parser.add_argument("--model_id", type=str, default=os.environ.get("WAN_MODEL_ID"))
    parser.add_argument("--models_dir", type=str, default=os.environ.get("SVWAM_MODELS_DIR"))
    parser.add_argument("--transformer_subdir", type=str, default="transformer", choices=["transformer", "transformer_ema"])
    parser.add_argument("--stats_path", type=str, default=os.environ.get("SVWAM_STATS_PATH"))
    parser.add_argument("--t5_embedding_path", type=str, default=os.environ.get("SVWAM_T5_EMBEDDING_PATH"))
    parser.add_argument("--per_view_width", type=int, default=448)
    parser.add_argument("--per_view_height", type=int, default=224)
    parser.add_argument("--history_frames", type=int, default=4)
    parser.add_argument("--history_action_tokens", type=int, default=0, help="deprecated; history action tokens are not used")
    parser.add_argument("--action_chunk", type=int, default=12)
    parser.add_argument("--future_action_tokens", type=int, default=12)
    parser.add_argument("--num_frames", type=int, default=12)
    parser.add_argument("--front_view_index", type=int, default=1)
    parser.add_argument("--num_inference_steps", type=int, default=10)
    parser.add_argument("--guidance_scale", type=float, default=0.0)
    parser.add_argument("--norm_mode", type=str, default="epona_relative", choices=["minmax", "zscore", "diffusiondrive_ego", "epona_relative"])
    parser.add_argument("--state_norm_mode", type=str, default="minmax", choices=["none", "minmax", "zscore", "diffusiondrive_ego"])
    parser.add_argument("--state_dim", type=int, default=8)
    parser.add_argument("--action_dim", type=int, default=3)
    parser.add_argument("--crop_mode", type=str, default="center", choices=["center", "random"])
    parser.add_argument("--resize_first_width", type=int, default=455)
    parser.add_argument("--resize_first_height", type=int, default=256)
    parser.add_argument("--num_samples", type=int, default=8)
    parser.add_argument("--sample_indices", type=str, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--return_images", action="store_true")
    parser.add_argument("--vis_fps", type=int, default=2)
    parser.add_argument("--output_dir", type=str, default=None)
    return parser


def create_dataset(args) -> OpenSceneDataset:
    return OpenSceneDataset(
        data_path=args.data_path,
        split=args.split,
        exclude_tail_frames=args.future_action_tokens,
        history_num_frames=args.history_frames,
        future_offsets=list(range(1, args.future_action_tokens + 1)),
        future_action_mode="step",
        image_frame_offsets=list(range(-(args.history_frames - 1), args.future_action_tokens + 1)),
        index_cache_path=args.index_cache_path,
        load_images=True,
    )


def resolve_sample_indices(args, dataset: OpenSceneDataset) -> list[int]:
    total = len(dataset)
    if args.sample_indices:
        sample_indices = [int(x.strip()) for x in args.sample_indices.split(",") if x.strip()]
        if not sample_indices:
            raise ValueError("--sample_indices was provided but no valid indices were parsed")
        return sample_indices
    if total < args.num_samples:
        raise ValueError(f"dataset only has {total} samples, requested {args.num_samples}")
    return np.linspace(0, total - 1, args.num_samples, dtype=int).tolist()


def run_demo(
    args,
    sample_indices: list[int] | None = None,
    sample_overrides: dict[int, dict] | None = None,
    dataset: OpenSceneDataset | None = None,
) -> Path:
    device = torch.device(args.device)
    dtype = _resolve_dtype(args.dtype)

    models_dir = Path(args.models_dir)
    ckpt_dir = _find_latest_checkpoint(models_dir)
    transformer_path = ckpt_dir / args.transformer_subdir
    if not transformer_path.exists():
        raise FileNotFoundError(f"Missing transformer weights: {transformer_path}")

    if args.output_dir is None:
        output_dir = Path("outputs") / f"navsim_action_demo_{ckpt_dir.name}_{args.transformer_subdir}"
    else:
        output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if dataset is None:
        dataset = create_dataset(args)

    if sample_indices is None:
        sample_indices = resolve_sample_indices(args, dataset)
    else:
        sample_indices = [int(idx) for idx in sample_indices]
    total_samples = len(sample_indices)

    stats = load_stats(args.stats_path)
    norm_tensors = extract_normalization_tensors(
        stats,
        device=device,
        state_dim=args.state_dim,
        action_dim=args.action_dim,
    )
    t5_embedding = torch.load(args.t5_embedding_path, map_location="cpu")
    if isinstance(t5_embedding, dict):
        if "t5_embedding" in t5_embedding:
            t5_embedding = t5_embedding["t5_embedding"]
        elif "prompt_embeds" in t5_embedding:
            t5_embedding = t5_embedding["prompt_embeds"]
        else:
            t5_embedding = next(iter(t5_embedding.values()))
    if not isinstance(t5_embedding, torch.Tensor):
        t5_embedding = torch.as_tensor(t5_embedding)
    t5_embedding = pad_t5_embedding(t5_embedding.to(dtype=torch.float32), target_len=64)

    vae = AutoencoderKLWan.from_pretrained(args.model_id, subfolder="vae", torch_dtype=torch.bfloat16)
    transformer = CasualWorldActionTransformer.from_pretrained(str(transformer_path)).to(dtype)
    scheduler = FlowMatchEulerDiscreteScheduler(shift=5.0)
    pipe = WAPipeline(
        tokenizer=None,
        text_encoder=None,
        vae=vae,
        scheduler=scheduler,
        image_processor=None,
        image_encoder=None,
        transformer=transformer,
        transformer_2=None,
        expand_timesteps=True,
        prepend_first_history_frame_for_vae=1,
        drop_initial_latent_frames=1,
    )
    pipe.to(device)

    manifest = {
        "checkpoint_dir": str(ckpt_dir),
        "transformer_path": str(transformer_path),
        "num_inference_steps": int(args.num_inference_steps),
        "guidance_scale": float(args.guidance_scale),
        "norm_mode": args.norm_mode,
        "state_norm_mode": args.state_norm_mode,
        "return_images": bool(args.return_images),
        "vis_fps": int(args.vis_fps),
        "sample_indices": sample_indices,
        "samples": [],
    }

    overview_paths = []
    ego_status_paths = []
    for demo_id, dataset_idx in enumerate(sample_indices):
        sample_override = sample_overrides.get(int(dataset_idx), {}) if sample_overrides is not None else {}
        sample = dataset[int(dataset_idx)]
        anchor_frame_index = max(0, int(args.history_frames) - 1)
        _, front_image, front_meta = _build_processed_views(
            sample,
            dst_width=args.per_view_width,
            dst_height=args.per_view_height,
            anchor_frame_index=anchor_frame_index,
            resize_first_width=args.resize_first_width,
            resize_first_height=args.resize_first_height,
        )
        input_mosaic_video = _build_processed_multiview_video(
            sample,
            dst_width=args.per_view_width,
            dst_height=args.per_view_height,
            resize_first_width=args.resize_first_width,
            resize_first_height=args.resize_first_height,
        )
        state = build_state_history_from_sample(
            sample,
            history_frames=args.history_frames,
            state_dim=args.state_dim,
        )
        history_ego_status = state.cpu().numpy().astype(np.float32, copy=False)
        gt_action_t = torch.as_tensor(sample["future_action"], dtype=torch.float32)
        if gt_action_t.ndim == 1:
            gt_action_t = gt_action_t.unsqueeze(0)
        gt_action_t = gt_action_t[: args.future_action_tokens, : args.action_dim]
        gt_action = gt_action_t.cpu().numpy().astype(np.float32, copy=False)
        future_ego_status = _load_future_ego_status(
            dataset,
            dataset_index=int(dataset_idx),
            state_dim=args.state_dim,
        )
        norm_state = normalize_state(state.to(device=device), norm_tensors, mode=args.state_norm_mode).to(device=device, dtype=dtype)
        generator = torch.Generator(device=device).manual_seed(int(args.seed) + demo_id)
        ref_video = build_ref_video_from_sample(
            sample,
            history_frames=args.history_frames,
            per_view_width=args.per_view_width,
            per_view_height=args.per_view_height,
            resize_first_width=args.resize_first_width,
            resize_first_height=args.resize_first_height,
            view_keys=VIEW_KEYS,
        )

        pred_images, pred_action_norm = pipe(
            image=ref_video.to(device=device, dtype=torch.float32),
            action_chunk=args.action_chunk,
            state=norm_state,
            height=args.per_view_height,
            width=args.per_view_width * len(VIEW_KEYS),
            num_frames=args.num_frames,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.num_inference_steps,
            action_only=not args.return_images,
            return_dict=False,
            prompt_embeds=t5_embedding.unsqueeze(0).to(device=device, dtype=torch.float32),
            generator=generator,
            history_action_tokens=0,
            clean_prefix_frames=args.history_frames,
        )
        pred_action = denormalize_action(
            pred_action_norm[0].float(),
            norm_tensors,
            mode=args.norm_mode,
        )
        pred_action = pred_action[: args.future_action_tokens]
        pred_action = pred_action.detach().cpu().numpy()
        if args.norm_mode == "epona_relative":
            gt_action = accumulate_relative_pose_sequence(torch.from_numpy(gt_action)).cpu().numpy()
            pred_action = accumulate_relative_pose_sequence(torch.from_numpy(pred_action)).cpu().numpy()

        sample_tag = sample_override.get("sample_tag")
        if sample_tag:
            sample_dir = output_dir / f"sample_{demo_id:02d}_{sample_tag}"
        else:
            sample_dir = output_dir / f"sample_{demo_id:02d}_idx_{int(dataset_idx)}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        title = f"sample={demo_id} idx={dataset_idx} log={sample['log_name']} frame={int(sample['frame_index'])}"
        if "token" in sample_override:
            title += f" token={sample_override['token']}"
        overview_path = sample_dir / "overview.png"
        _plot_sample_figure(front_image, gt_action, pred_action, front_meta, title, overview_path)
        ego_status_path = sample_dir / "egostatus_timeline.png"
        _plot_ego_status_figure(history_ego_status, future_ego_status, title, ego_status_path)
        overview_paths.append(overview_path)
        ego_status_paths.append(ego_status_path)

        np.save(sample_dir / "pred_action.npy", pred_action)
        np.save(sample_dir / "gt_action.npy", gt_action)
        np.save(sample_dir / "history_egostatus.npy", history_ego_status)
        np.save(sample_dir / "future_egostatus.npy", future_ego_status)
        np.save(sample_dir / "egostatus_timeline.npy", np.concatenate([history_ego_status, future_ego_status], axis=0))
        Image.fromarray(front_image, mode="RGB").save(sample_dir / "front_image.png")
        if args.return_images and pred_images is not None:
            pred_video = pred_images[0].detach().cpu()
            pred_video = _mosaic_multiview_video(
                pred_video,
                per_view_width=args.per_view_width,
                per_view_height=args.per_view_height,
            )
            _save_video(torch.from_numpy(input_mosaic_video), sample_dir / "input_visual.mp4", fps=int(args.vis_fps))
            _save_video(pred_video, sample_dir / "pred_visual.mp4", fps=int(args.vis_fps))
        with open(sample_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dataset_index": int(dataset_idx),
                    "log_name": str(sample["log_name"]),
                    "frame_index": int(sample["frame_index"]),
                    "episode_index": int(sample["episode_index"]),
                    "seed": int(args.seed) + demo_id,
                    "return_images": bool(args.return_images),
                    "anchor_frame_index": int(anchor_frame_index),
                    "future_egostatus_state_names": STATE_NAMES[: int(future_ego_status.shape[1])],
                    **sample_override,
                },
                f,
                indent=2,
            )
        with open(sample_dir / "future_egostatus.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "state_names": STATE_NAMES[: int(future_ego_status.shape[1])],
                    "history_egostatus": history_ego_status.tolist(),
                    "future_egostatus": future_ego_status.tolist(),
                    "egostatus_timeline": np.concatenate([history_ego_status, future_ego_status], axis=0).tolist(),
                },
                f,
                indent=2,
            )
        manifest["samples"].append(
            {
                "dataset_index": int(dataset_idx),
                "log_name": str(sample["log_name"]),
                "frame_index": int(sample["frame_index"]),
                "episode_index": int(sample["episode_index"]),
                "output_dir": str(sample_dir),
                "anchor_frame_index": int(anchor_frame_index),
                **sample_override,
            }
        )
        print(f"[{demo_id + 1}/{total_samples}] saved {overview_path}")

    _make_grid(overview_paths, output_dir / "overview_grid.png", cols=2)
    _make_grid(ego_status_paths, output_dir / "future_egostatus_grid.png", cols=2)
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(output_dir)
    return output_dir


def main():
    args = build_parser().parse_args()
    run_demo(args)


if __name__ == "__main__":
    main()

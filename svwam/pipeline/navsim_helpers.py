from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F


NAVSIM_VIEW_KEYS = [
    "observation.images.cam_left_front",
    "observation.images.cam_front",
    "observation.images.cam_right_front",
    "observation.images.cam_right_rear",
    "observation.images.cam_rear",
    "observation.images.cam_left_rear",
]

NAVSIM_VIEW_ATTR_TO_KEY = {
    "cam_l0": "observation.images.cam_left_front",
    "cam_f0": "observation.images.cam_front",
    "cam_r0": "observation.images.cam_right_front",
    "cam_r1": "observation.images.cam_right_rear",
    "cam_b0": "observation.images.cam_rear",
    "cam_l1": "observation.images.cam_left_rear",
}

# Reverse lookup (full observation key -> navsim camera attr) plus predefined
# view layouts for the 1 / 3 / 6 view ablations. The order of each layout must
# match the training-time `view_keys` ordering so the model sees views in the
# same left->right arrangement it was trained on.
_NAVSIM_KEY_TO_ATTR = {key: attr for attr, key in NAVSIM_VIEW_ATTR_TO_KEY.items()}

NAVSIM_VIEW_LAYOUTS = {
    1: ["observation.images.cam_front"],
    3: [
        "observation.images.cam_left_front",
        "observation.images.cam_front",
        "observation.images.cam_right_front",
    ],
    6: list(NAVSIM_VIEW_ATTR_TO_KEY.values()),
}


def select_navsim_view_attr_to_key(num_views=None, view_keys=None):
    """Return an ordered {camera_attr: observation_key} subset for eval.

    Pass an explicit ``view_keys`` (list of full observation keys) to select
    exactly those views in that order, or ``num_views`` in {1, 3, 6} to use a
    predefined layout. ``view_keys`` wins when both are given. Defaults to the
    full 6-view layout, so existing 6-view eval is unchanged.
    """
    if view_keys is None:
        n = 6 if num_views is None else int(num_views)
        if n not in NAVSIM_VIEW_LAYOUTS:
            raise ValueError(
                f"Unsupported num_views={n}; expected one of "
                f"{sorted(NAVSIM_VIEW_LAYOUTS)} or pass an explicit view_keys list."
            )
        view_keys = NAVSIM_VIEW_LAYOUTS[n]
    selected = {}
    for key in view_keys:
        attr = _NAVSIM_KEY_TO_ATTR.get(key)
        if attr is None:
            raise ValueError(
                f"Unknown navsim view key {key!r}; "
                f"known keys: {sorted(_NAVSIM_KEY_TO_ATTR)}"
            )
        selected[attr] = key
    if not selected:
        raise ValueError("Resolved an empty view set; check num_views/view_keys.")
    return selected


def center_crop_resize_uint8(
    image_hwc: np.ndarray,
    dst_width: int,
    dst_height: int,
    resize_first_width: int | None = None,
    resize_first_height: int | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    image = Image.fromarray(image_hwc.astype(np.uint8), mode="RGB")
    width, height = image.size
    if resize_first_width is not None and resize_first_height is not None:
        new_width = int(resize_first_width)
        new_height = int(resize_first_height)
    else:
        if float(dst_height) / height < float(dst_width) / width:
            new_height = int(round(float(dst_width) / width * height))
            new_width = dst_width
        else:
            new_height = dst_height
            new_width = int(round(float(dst_height) / height * width))
    x1 = (new_width - dst_width) // 2
    y1 = (new_height - dst_height) // 2
    tensor = F.pil_to_tensor(image)
    tensor = F.resize(tensor, (new_height, new_width), InterpolationMode.BILINEAR)
    tensor = F.crop(tensor, y1, x1, dst_height, dst_width)
    out = tensor.permute(1, 2, 0).contiguous().cpu().numpy().astype(np.uint8)
    meta = {
        "orig_height": float(height),
        "orig_width": float(width),
        "resized_height": float(new_height),
        "resized_width": float(new_width),
        "crop_y": float(y1),
        "crop_x": float(x1),
        "dst_height": float(dst_height),
        "dst_width": float(dst_width),
    }
    return out, meta


def camera_image_to_uint8_hwc(camera: Any) -> np.ndarray:
    image = getattr(camera, "image", None)
    if image is None:
        raise ValueError("Required camera image is missing")
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] not in (1, 3):
        raise ValueError(f"Unexpected camera image shape: {image.shape}")
    if image.shape[2] == 1:
        image = np.repeat(image, 3, axis=2)
    if image.dtype != np.uint8:
        image_f = image.astype(np.float32)
        if image_f.size > 0 and float(image_f.max()) <= 1.0:
            image_f = image_f * 255.0
        image = np.clip(image_f, 0.0, 255.0).astype(np.uint8)
    return image


def build_ref_video_from_view_frames(
    view_frames_by_key: Mapping[str, np.ndarray],
    history_frames: int,
    per_view_width: int,
    per_view_height: int,
    resize_first_width: int | None = None,
    resize_first_height: int | None = None,
    view_keys: Sequence[str] = NAVSIM_VIEW_KEYS,
) -> torch.Tensor:
    frames_by_view = []
    history_frames = int(history_frames)
    for key in view_keys:
        if key not in view_frames_by_key:
            raise KeyError(f"missing view key: {key}")
        view_frames = np.asarray(view_frames_by_key[key])
        if view_frames.ndim != 4 or view_frames.shape[-1] not in (1, 3):
            raise ValueError(f"Expected [T,H,W,C] view frames for {key}, got {view_frames.shape}")
        if int(view_frames.shape[0]) < history_frames:
            raise ValueError(
                f"Expected at least {history_frames} history frames for {key}, got {view_frames.shape[0]}"
            )
        proc_frames = []
        for frame in view_frames[-history_frames:]:
            proc, _ = center_crop_resize_uint8(
                frame,
                dst_width=per_view_width,
                dst_height=per_view_height,
                resize_first_width=resize_first_width,
                resize_first_height=resize_first_height,
            )
            proc_frames.append(proc)
        view_arr = np.stack(proc_frames, axis=0)
        frames_by_view.append(torch.from_numpy(view_arr).permute(0, 3, 1, 2).contiguous().float() / 255.0)
    video_tchw = torch.cat(frames_by_view, dim=-1)
    video_bcthw = video_tchw.permute(1, 0, 2, 3).unsqueeze(0).contiguous()
    return video_bcthw * 2.0 - 1.0


def build_ref_video_from_sample(
    sample: Mapping[str, np.ndarray],
    history_frames: int,
    per_view_width: int,
    per_view_height: int,
    resize_first_width: int | None = None,
    resize_first_height: int | None = None,
    view_keys: Sequence[str] = NAVSIM_VIEW_KEYS,
) -> torch.Tensor:
    history_frames = int(history_frames)
    view_frames_by_key = {
        key: np.asarray(sample[key], dtype=np.uint8)[:history_frames] for key in view_keys
    }
    return build_ref_video_from_view_frames(
        view_frames_by_key=view_frames_by_key,
        history_frames=history_frames,
        per_view_width=per_view_width,
        per_view_height=per_view_height,
        resize_first_width=resize_first_width,
        resize_first_height=resize_first_height,
        view_keys=view_keys,
    )


def build_state_history_from_sample(
    sample: Mapping[str, np.ndarray | torch.Tensor],
    history_frames: int,
    state_dim: int,
    state_key: str = "observation.state",
) -> torch.Tensor:
    state = sample[state_key]
    if not isinstance(state, torch.Tensor):
        state = torch.as_tensor(state, dtype=torch.float32)
    else:
        state = state.to(dtype=torch.float32)
    if state.ndim == 1:
        state = state.unsqueeze(0)
    return state[-int(history_frames) :, : int(state_dim)].contiguous()


def build_ref_video_from_camera_history(
    camera_history: Sequence[Any],
    history_frames: int,
    per_view_width: int,
    per_view_height: int,
    resize_first_width: int | None = None,
    resize_first_height: int | None = None,
    view_attr_to_key: Mapping[str, str] = NAVSIM_VIEW_ATTR_TO_KEY,
) -> torch.Tensor:
    camera_history = list(camera_history)
    history_frames = int(history_frames)
    if len(camera_history) < history_frames:
        raise ValueError(f"Expected at least {history_frames} camera history frames, got {len(camera_history)}")
    camera_history = camera_history[-history_frames:]
    view_frames_by_key = {}
    for attr, key in view_attr_to_key.items():
        frames = [camera_image_to_uint8_hwc(getattr(cameras, attr)) for cameras in camera_history]
        view_frames_by_key[key] = np.stack(frames, axis=0)
    return build_ref_video_from_view_frames(
        view_frames_by_key=view_frames_by_key,
        history_frames=history_frames,
        per_view_width=per_view_width,
        per_view_height=per_view_height,
        resize_first_width=resize_first_width,
        resize_first_height=resize_first_height,
        view_keys=list(view_attr_to_key.values()),
    )


def build_history_action_from_sample(
    sample: Mapping[str, np.ndarray | torch.Tensor],
    history_action_tokens: int,
    action_dim: int,
    action_key: str = "history_action",
) -> torch.Tensor:
    history_action = sample[action_key]
    if not isinstance(history_action, torch.Tensor):
        history_action = torch.as_tensor(history_action, dtype=torch.float32)
    else:
        history_action = history_action.to(dtype=torch.float32)
    if history_action.ndim == 1:
        history_action = history_action.unsqueeze(0)
    return history_action[-int(history_action_tokens) :, : int(action_dim)].contiguous()


def driving_command_to_vec4(driving_command: np.ndarray | int | float) -> np.ndarray:
    arr = np.asarray(driving_command)
    if arr.ndim == 0:
        onehot = np.zeros((4,), dtype=np.float32)
        idx = int(arr)
        if 0 <= idx < 4:
            onehot[idx] = 1.0
        return onehot
    arr = arr.reshape(-1).astype(np.float32)
    if arr.shape[0] >= 4:
        return arr[:4]
    output = np.zeros((4,), dtype=np.float32)
    output[: arr.shape[0]] = arr
    return output


def build_state_from_ego_status(ego_status: Any) -> np.ndarray:
    command = driving_command_to_vec4(getattr(ego_status, "driving_command"))
    velocity = np.asarray(getattr(ego_status, "ego_velocity"), dtype=np.float32).reshape(-1)
    acceleration = np.asarray(getattr(ego_status, "ego_acceleration"), dtype=np.float32).reshape(-1)
    state = np.concatenate([command, velocity[:2], acceleration[:2]], axis=0).astype(np.float32)
    if state.shape[0] != 8:
        raise ValueError(f"Expected NAVSIM state dim 8, got {state.shape[0]}")
    return state


def build_state_history_from_ego_statuses(
    ego_statuses: Sequence[Any],
    history_frames: int,
    state_dim: int,
) -> torch.Tensor:
    ego_statuses = list(ego_statuses)
    history_frames = int(history_frames)
    if len(ego_statuses) < history_frames:
        raise ValueError(f"Expected at least {history_frames} ego status frames, got {len(ego_statuses)}")
    state = np.stack(
        [build_state_from_ego_status(status) for status in ego_statuses[-history_frames:]],
        axis=0,
    ).astype(np.float32, copy=False)
    if int(state_dim) < state.shape[-1]:
        state = state[:, : int(state_dim)]
    elif int(state_dim) > state.shape[-1]:
        state = np.pad(state, ((0, 0), (0, int(state_dim) - int(state.shape[-1]))), constant_values=0.0)
    return torch.from_numpy(state)


def _normalize_angle(angle: float | np.ndarray) -> float | np.ndarray:
    return np.arctan2(np.sin(angle), np.cos(angle))


def _convert_absolute_to_relative(origin_pose: np.ndarray, absolute_poses: np.ndarray) -> np.ndarray:
    theta = -float(origin_pose[2])
    rotation = np.asarray(
        [
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta), np.cos(theta)],
        ],
        dtype=np.float64,
    )
    relative = absolute_poses.astype(np.float64, copy=True)
    relative[..., :2] = relative[..., :2] - origin_pose[None, :2]
    relative[..., :2] = relative[..., :2] @ rotation.T
    relative[..., 2] = _normalize_angle(relative[..., 2] - origin_pose[2])
    return relative.astype(np.float32)


def build_history_action_from_ego_statuses(
    ego_statuses: Sequence[Any],
    history_action_tokens: int,
    action_dim: int,
) -> torch.Tensor:
    ego_statuses = list(ego_statuses)
    history_action_tokens = int(history_action_tokens)
    if len(ego_statuses) < history_action_tokens:
        raise ValueError(
            f"Expected at least {history_action_tokens} ego status frames for history action, got {len(ego_statuses)}"
        )
    # Match OpenSceneDataset._build_history_action(): negative adjacent pose
    # increments, with the current token fixed to zero.
    poses = [
        np.asarray(getattr(status, "ego_pose"), dtype=np.float32).reshape(-1)[:3].astype(np.float32, copy=False)
        for status in ego_statuses[-history_action_tokens:]
    ]
    history_action = np.zeros((history_action_tokens, int(action_dim)), dtype=np.float32)
    for pos in range(max(history_action_tokens - 1, 0)):
        delta = _convert_absolute_to_relative(poses[pos], poses[pos + 1][None, :])[0]
        history_action[pos, :3] = -delta[:3]
    return torch.from_numpy(history_action)

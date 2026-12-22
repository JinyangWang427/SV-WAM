import bisect
import json
import os
import pickle
from collections import OrderedDict
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch
from PIL import Image

from .base_dataset import BaseDataset
from .dataset import load_config, register_dataset


DEFAULT_CAMERA_MAPPING = {
    "observation.images.cam_left_front": "cam_l0",
    "observation.images.cam_front": "cam_f0",
    "observation.images.cam_right_front": "cam_r0",
    "observation.images.cam_right_rear": "cam_r2",
    "observation.images.cam_rear": "cam_b0",
    "observation.images.cam_left_rear": "cam_l2",
}

DEFAULT_TASK = "predict the future ego trajectory and six-view driving video"
DEFAULT_FUTURE_OFFSETS = list(range(4, 41, 4))


def _normalize_angle(angle: float | np.ndarray) -> float | np.ndarray:
    return np.arctan2(np.sin(angle), np.cos(angle))


def _quat_wxyz_to_yaw(quaternion_wxyz: Iterable[float]) -> float:
    w, x, y, z = [float(v) for v in quaternion_wxyz]
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(np.arctan2(siny_cosp, cosy_cosp))


def _extract_global_pose(frame_dict: Mapping) -> np.ndarray:
    translation = frame_dict["ego2global_translation"]
    rotation = frame_dict["ego2global_rotation"]
    return np.asarray(
        [float(translation[0]), float(translation[1]), _quat_wxyz_to_yaw(rotation)],
        dtype=np.float64,
    )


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


def _build_state(frame_dict: Mapping) -> np.ndarray:
    driving_command = np.asarray(frame_dict["driving_command"], dtype=np.float32).reshape(-1)
    ego_dynamic_state = np.asarray(frame_dict["ego_dynamic_state"], dtype=np.float32).reshape(-1)
    state = np.concatenate([driving_command, ego_dynamic_state], axis=0)
    if state.shape[0] != 8:
        raise ValueError(f"Expected NAVSIM state dim 8 ([command(4), vx, vy, ax, ay]), got {state.shape[0]}")
    return state


def _build_state_history(frames: list[Mapping], anchor_idx: int, history_num_frames: int) -> np.ndarray:
    if history_num_frames <= 0:
        raise ValueError(f"history_num_frames must be positive, got {history_num_frames}")
    states = []
    for frame_idx in range(anchor_idx - history_num_frames + 1, anchor_idx + 1):
        if frame_idx < 0 or frame_idx >= len(frames):
            raise IndexError(
                f"state history frame index {frame_idx} out of range for anchor_idx={anchor_idx}, "
                f"history_num_frames={history_num_frames}, total_frames={len(frames)}"
            )
        states.append(_build_state(frames[frame_idx]))
    return np.stack(states, axis=0).astype(np.float32, copy=False)


def _build_history_action(frames: list[Mapping], anchor_idx: int, history_num_frames: int) -> np.ndarray:
    if history_num_frames <= 0:
        return np.zeros((0, 3), dtype=np.float32)
    action = np.zeros((history_num_frames, 3), dtype=np.float32)
    # Historical tokens are clean priors: negative adjacent increments, and current token fixed to zero.
    for pos in range(history_num_frames - 1):
        prev_idx = anchor_idx - history_num_frames + 1 + pos
        next_idx = prev_idx + 1
        if prev_idx < 0 or next_idx >= len(frames):
            continue
        prev_pose = _extract_global_pose(frames[prev_idx])
        next_pose = _extract_global_pose(frames[next_idx])[None, :]
        delta = _convert_absolute_to_relative(prev_pose, next_pose)[0]
        action[pos] = -delta
    action[-1] = 0.0
    return action


def _build_future_action(
    frames: list[Mapping],
    anchor_idx: int,
    future_offsets: list[int],
    mode: str = "anchor",
) -> np.ndarray:
    action = np.zeros((len(future_offsets), 3), dtype=np.float32)
    if mode == "anchor":
        anchor_pose = _extract_global_pose(frames[anchor_idx])
        valid_absolute_poses = []
        valid_positions = []
        for pos, offset in enumerate(future_offsets):
            frame_idx = anchor_idx + int(offset)
            if 0 <= frame_idx < len(frames):
                valid_positions.append(pos)
                valid_absolute_poses.append(_extract_global_pose(frames[frame_idx]))
        if valid_positions:
            relative = _convert_absolute_to_relative(anchor_pose, np.stack(valid_absolute_poses, axis=0))
            action[np.asarray(valid_positions, dtype=np.int64)] = relative
        return action

    if mode == "step":
        for pos, offset in enumerate(future_offsets):
            prev_offset = 0 if pos == 0 else int(future_offsets[pos - 1])
            prev_idx = anchor_idx + prev_offset
            frame_idx = anchor_idx + int(offset)
            if 0 <= prev_idx < len(frames) and 0 <= frame_idx < len(frames):
                prev_pose = _extract_global_pose(frames[prev_idx])
                current_pose = _extract_global_pose(frames[frame_idx])[None, :]
                action[pos] = _convert_absolute_to_relative(prev_pose, current_pose)[0]
        return action

    raise ValueError(f"Unsupported future action mode: {mode}")
    return action


def _get_camera_relative_path(frame_dict: Mapping, sensor_name: str) -> Path:
    camera_dict = {str(k).lower(): v for k, v in dict(frame_dict["cams"]).items()}
    sensor_name = str(sensor_name).lower()
    if sensor_name not in camera_dict:
        raise KeyError(f"Camera {sensor_name} not found in frame cams keys={list(camera_dict.keys())}")
    return Path(camera_dict[sensor_name]["data_path"])


def _get_camera_entry(frame_dict: Mapping, sensor_name: str) -> Mapping:
    camera_dict = {str(k).lower(): v for k, v in dict(frame_dict["cams"]).items()}
    sensor_name = str(sensor_name).lower()
    if sensor_name not in camera_dict:
        raise KeyError(f"Camera {sensor_name} not found in frame cams keys={list(camera_dict.keys())}")
    return camera_dict[sensor_name]


def _extract_front_camera_meta(frame_dict: Mapping, sensor_name: str) -> dict[str, np.ndarray]:
    camera_entry = _get_camera_entry(frame_dict, sensor_name)
    return {
        "cam_intrinsic": np.asarray(camera_entry["cam_intrinsic"], dtype=np.float32),
        "distortion": np.asarray(camera_entry.get("distortion", np.zeros(5, dtype=np.float32)), dtype=np.float32).reshape(-1),
        "sensor2lidar_rotation": np.asarray(camera_entry["sensor2lidar_rotation"], dtype=np.float32),
        "sensor2lidar_translation": np.asarray(camera_entry["sensor2lidar_translation"], dtype=np.float32).reshape(-1),
        "lidar2ego_rotation": np.asarray(frame_dict["lidar2ego_rotation"], dtype=np.float32).reshape(-1),
        "lidar2ego_translation": np.asarray(frame_dict["lidar2ego_translation"], dtype=np.float32).reshape(-1),
    }


def _resolve_image_path(sensor_blobs_dir: Path, relative_path: Path, sensor_name: str) -> Path:
    candidates = [sensor_blobs_dir / relative_path, sensor_blobs_dir.parent / relative_path]
    if sensor_blobs_dir.is_dir():
        for child_dir in sensor_blobs_dir.iterdir():
            if child_dir.is_dir():
                candidates.append(child_dir / relative_path)

    image_path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if image_path is None:
        tried = [str(candidate) for candidate in candidates]
        raise FileNotFoundError(f"Missing image file for {sensor_name}. Tried: {tried}")
    return image_path


def _load_rgb_image(sensor_blobs_dir: Path, frame_dict: Mapping, sensor_name: str) -> np.ndarray:
    relative_path = _get_camera_relative_path(frame_dict, sensor_name)
    image_path = _resolve_image_path(sensor_blobs_dir, relative_path, sensor_name)

    with Image.open(image_path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _load_rgb_image_sequence(
    sensor_blobs_dir: Path,
    frames: list[Mapping],
    anchor_idx: int,
    sensor_name: str,
    frame_offsets: list[int],
) -> np.ndarray:
    images = []
    for offset in frame_offsets:
        frame_idx = anchor_idx + int(offset)
        if frame_idx < 0 or frame_idx >= len(frames):
            raise IndexError(
                f"Frame index {frame_idx} is out of range for anchor_idx={anchor_idx}, "
                f"offset={offset}, total_frames={len(frames)}"
            )
        images.append(_load_rgb_image(sensor_blobs_dir, frames[frame_idx], sensor_name))
    return np.stack(images, axis=0)


def _resolve_data_dir(root: Path, folder_name: str, split: str | None) -> Path:
    direct = root / folder_name
    if not direct.exists():
        raise FileNotFoundError(f"Missing folder under {root}: {folder_name}")
    if split is not None and (direct / split).exists():
        return direct / split
    return direct


def _load_camera_mapping(camera_mapping: dict[str, str] | None, camera_mapping_json: str | None) -> dict[str, str]:
    if camera_mapping is not None:
        return {str(key): str(value) for key, value in dict(camera_mapping).items()}
    if camera_mapping_json is None:
        return dict(DEFAULT_CAMERA_MAPPING)
    mapping_path = Path(camera_mapping_json)
    if mapping_path.is_file():
        return json.loads(mapping_path.read_text(encoding="utf-8"))
    return json.loads(camera_mapping_json)


def _load_t5_embedding(path: str | None) -> torch.Tensor | None:
    if path is None:
        return None
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        if "t5_embedding" in obj:
            obj = obj["t5_embedding"]
        elif "prompt_embeds" in obj:
            obj = obj["prompt_embeds"]
        elif "condition_dict" in obj and isinstance(obj["condition_dict"], dict) and "prompt_embeds" in obj["condition_dict"]:
            obj = obj["condition_dict"]["prompt_embeds"]
        else:
            obj = next(iter(obj.values()))
    if not isinstance(obj, torch.Tensor):
        obj = torch.as_tensor(obj)
    return obj.detach().cpu().to(dtype=torch.float32)


@register_dataset
class OpenSceneDataset(BaseDataset):
    def __init__(
        self,
        data_path: str | None = None,
        openscene_root: str | None = None,
        meta_datas_dir: str | None = None,
        sensor_blobs_dir: str | None = None,
        split: str | None = None,
        camera_mapping: dict[str, str] | None = None,
        camera_mapping_json: str | None = None,
        future_offsets: list[int] | None = None,
        future_action_mode: str = "anchor",
        history_num_frames: int = 1,
        image_frame_offsets: list[int] | None = None,
        task: str = DEFAULT_TASK,
        robot_type: str = "autodrive",
        log_names_path: str | None = None,
        max_logs: int = 0,
        exclude_tail_frames: int | None = None,
        load_images: bool = True,
        t5_embedding_path: str | None = None,
        log_frame_cache_size: int = 2,
        index_cache_path: str | None = None,
        token_filter_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        data_path = data_path or openscene_root
        super().__init__(data_path=data_path)
        self.openscene_root = openscene_root or data_path
        self.meta_datas_dir = meta_datas_dir
        self.sensor_blobs_dir = sensor_blobs_dir
        self.split = split
        self.camera_mapping = _load_camera_mapping(camera_mapping, camera_mapping_json)
        self.future_offsets = [int(i) for i in (future_offsets or DEFAULT_FUTURE_OFFSETS)]
        self.future_action_mode = str(future_action_mode)
        self.history_num_frames = int(history_num_frames)
        self.task = str(task)
        self.robot_type = str(robot_type)
        self.log_names_path = log_names_path
        self.max_logs = int(max_logs)
        default_tail = max(self.future_offsets) if self.future_offsets else 0
        self.exclude_tail_frames = int(exclude_tail_frames) if exclude_tail_frames is not None else default_tail
        self.history_frame_offsets = list(range(-max(0, self.history_num_frames - 1), 1))
        self.image_frame_offsets = (
            [int(i) for i in image_frame_offsets]
            if image_frame_offsets is not None
            else (self.history_frame_offsets + [int(i) for i in self.future_offsets])
        )
        self.image_frame_offsets = sorted(set(self.image_frame_offsets))
        self.load_images = bool(load_images)
        self.t5_embedding_path = t5_embedding_path
        self.log_frame_cache_size = max(1, int(log_frame_cache_size))
        self.index_cache_path = index_cache_path
        self.token_filter_path = token_filter_path
        self.kwargs = kwargs

        if self.future_action_mode not in {"anchor", "step"}:
            raise ValueError(f"future_action_mode must be one of ['anchor', 'step'], got {self.future_action_mode}")

        if self.history_num_frames <= 0:
            raise ValueError(f"history_num_frames must be positive, got {self.history_num_frames}")

        image_head = max(0, -min(self.image_frame_offsets)) if self.image_frame_offsets else 0
        state_head = max(0, self.history_num_frames - 1)
        self._head_trim_frames = max(image_head, state_head)
        image_tail = max(0, max(self.image_frame_offsets)) if self.image_frame_offsets else 0
        future_tail = max(self.future_offsets) if self.future_offsets else 0
        self._tail_trim_frames = max(self.exclude_tail_frames, image_tail, future_tail)

        self._meta_datas_dir: Path | None = None
        self._sensor_blobs_dir: Path | None = None
        self._log_paths: list[Path] | None = None
        self._valid_lengths: list[int] | None = None
        self._cumulative_lengths: list[int] | None = None
        self._index_lookup: list[int] | None = None
        self._frames_cache: OrderedDict[int, list[Mapping]] = OrderedDict()
        self._t5_embedding: torch.Tensor | None = None
        self.data_size = None

    @classmethod
    def load(cls, data_or_config: Any):
        config = load_config(data_or_config)
        keys = list(config.keys())
        for key in keys:
            if key.startswith("_"):
                config.pop(key)
        return cls(**config)

    def save(self, save_path: str, **kwargs: Any) -> None:
        raise NotImplementedError("OpenSceneDataset does not support save()")

    def _resolve_roots(self) -> tuple[Path, Path]:
        if self.meta_datas_dir is not None and self.sensor_blobs_dir is not None:
            return Path(self.meta_datas_dir).resolve(), Path(self.sensor_blobs_dir).resolve()
        if self.openscene_root is None:
            raise ValueError("Provide data_path/openscene_root, or both meta_datas_dir and sensor_blobs_dir.")
        root = Path(self.openscene_root).resolve()
        return _resolve_data_dir(root, "meta_datas", self.split), _resolve_data_dir(root, "sensor_blobs", self.split)

    def _resolve_log_paths(self, meta_datas_dir: Path) -> list[Path]:
        log_paths = sorted(meta_datas_dir.rglob("*.pkl"))
        if self.log_names_path:
            keep_names = {
                line.strip()
                for line in Path(self.log_names_path).read_text(encoding="utf-8").splitlines()
                if line.strip()
            }
            log_paths = [path for path in log_paths if path.stem in keep_names or path.name in keep_names]
        if self.max_logs > 0:
            log_paths = log_paths[: self.max_logs]
        if not log_paths:
            raise FileNotFoundError(f"No .pkl logs found under {meta_datas_dir}")
        return log_paths

    def _default_index_cache_path(self, meta_datas_dir: Path) -> Path:
        suffix = f"{self.split or 'all'}_{self._head_trim_frames}_{self._tail_trim_frames}_{len(self.future_offsets)}"
        default_path = meta_datas_dir / f".openscene_index_{suffix}.json"
        if os.access(meta_datas_dir, os.W_OK):
            return default_path
        cache_root = Path(os.environ.get("OPENSCENE_INDEX_CACHE_DIR", "outputs/cache"))
        dataset_tag = meta_datas_dir.parent.parent.name if meta_datas_dir.parent.parent is not None else "openscene"
        return cache_root / f"{dataset_tag}_openscene_index_{suffix}.json"

    def _load_or_build_index(self, meta_datas_dir: Path, log_paths: list[Path]) -> tuple[list[int], list[int]]:
        cache_path = Path(self.index_cache_path) if self.index_cache_path is not None else self._default_index_cache_path(meta_datas_dir)
        if cache_path.is_file():
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                cached_paths = payload.get("log_paths", [])
                valid_lengths = payload.get("valid_lengths", [])
                if len(cached_paths) == len(log_paths) and len(valid_lengths) == len(log_paths):
                    current_paths = [str(path.relative_to(meta_datas_dir)) for path in log_paths]
                    if cached_paths == current_paths:
                        cumulative = np.cumsum(np.asarray(valid_lengths, dtype=np.int64)).tolist()
                        return [int(v) for v in valid_lengths], [int(v) for v in cumulative]
            except Exception as e:
                print(f"Failed to load OpenScene index cache {cache_path}: {e}")

        valid_lengths = []
        for log_path in log_paths:
            frames = pickle.loads(log_path.read_bytes())
            valid_lengths.append(max(0, len(frames) - self._head_trim_frames - self._tail_trim_frames))
        cumulative = np.cumsum(np.asarray(valid_lengths, dtype=np.int64)).tolist()

        payload = {
            "meta_datas_dir": str(meta_datas_dir),
            "split": self.split,
            "head_trim_frames": int(self._head_trim_frames),
            "tail_trim_frames": int(self._tail_trim_frames),
            "future_offsets": list(self.future_offsets),
            "future_action_mode": self.future_action_mode,
            "log_paths": [str(path.relative_to(meta_datas_dir)) for path in log_paths],
            "valid_lengths": valid_lengths,
        }
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as e:
            print(f"Failed to write OpenScene index cache {cache_path}: {e}")
        return valid_lengths, cumulative

    def open(self) -> None:
        if self._log_paths is not None:
            return
        self._meta_datas_dir, self._sensor_blobs_dir = self._resolve_roots()
        self._log_paths = self._resolve_log_paths(self._meta_datas_dir)
        self._valid_lengths, self._cumulative_lengths = self._load_or_build_index(self._meta_datas_dir, self._log_paths)
        self._index_lookup = self._build_token_index_lookup() if self.token_filter_path else None
        self.data_size = (
            len(self._index_lookup)
            if self._index_lookup is not None
            else (int(self._cumulative_lengths[-1]) if self._cumulative_lengths else 0)
        )
        self._t5_embedding = _load_t5_embedding(self.t5_embedding_path)

    def close(self) -> None:
        self._meta_datas_dir = None
        self._sensor_blobs_dir = None
        self._log_paths = None
        self._valid_lengths = None
        self._cumulative_lengths = None
        self._index_lookup = None
        self._frames_cache.clear()
        self._t5_embedding = None
        self.data_size = None
        super().close()

    def __len__(self) -> int:
        self.open()
        return int(self.data_size)

    def _resolve_index(self, index: int) -> tuple[int, int]:
        if self._cumulative_lengths is None or self._valid_lengths is None:
            raise RuntimeError("Dataset index is not initialized")
        if self._index_lookup is not None:
            if index < 0 or index >= len(self._index_lookup):
                raise IndexError(index)
            index = int(self._index_lookup[index])
        if index < 0 or index >= self._cumulative_lengths[-1]:
            raise IndexError(index)
        log_idx = bisect.bisect_right(self._cumulative_lengths, index)
        prev_total = 0 if log_idx == 0 else self._cumulative_lengths[log_idx - 1]
        frame_idx = index - prev_total
        if frame_idx >= self._valid_lengths[log_idx]:
            raise IndexError(index)
        return log_idx, frame_idx

    def _load_token_filter(self) -> set[str]:
        if not self.token_filter_path:
            return set()
        token_path = Path(self.token_filter_path)
        if not token_path.is_file():
            raise FileNotFoundError(f"token_filter_path does not exist: {token_path}")
        suffix = token_path.suffix.lower()
        if suffix == ".json":
            payload = json.loads(token_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                payload = payload.get("tokens", [])
            tokens = payload
        else:
            tokens = token_path.read_text(encoding="utf-8").splitlines()
        return {str(token).strip() for token in tokens if str(token).strip()}

    def _build_token_index_lookup(self) -> list[int]:
        if self._log_paths is None or self._valid_lengths is None or self._cumulative_lengths is None:
            raise RuntimeError("Dataset index is not initialized")
        keep_tokens = self._load_token_filter()
        if not keep_tokens:
            return []
        lookup: list[int] = []
        for log_idx, log_path in enumerate(self._log_paths):
            frames = pickle.loads(log_path.read_bytes())
            prev_total = 0 if log_idx == 0 else int(self._cumulative_lengths[log_idx - 1])
            valid_length = int(self._valid_lengths[log_idx])
            for local_frame_idx in range(valid_length):
                anchor_idx = local_frame_idx + self._head_trim_frames
                token = str(frames[anchor_idx].get("token", ""))
                if token in keep_tokens:
                    lookup.append(prev_total + local_frame_idx)
        if not lookup:
            raise ValueError(f"token_filter_path={self.token_filter_path} did not match any OpenScene frames")
        return lookup

    def _get_frames(self, log_idx: int) -> list[Mapping]:
        if log_idx in self._frames_cache:
            frames = self._frames_cache.pop(log_idx)
            self._frames_cache[log_idx] = frames
            return frames
        if self._log_paths is None:
            raise RuntimeError("Dataset log paths are not initialized")
        frames = pickle.loads(self._log_paths[log_idx].read_bytes())
        self._frames_cache[log_idx] = frames
        while len(self._frames_cache) > self.log_frame_cache_size:
            self._frames_cache.popitem(last=False)
        return frames

    def _get_data(self, index: int):
        self.open()
        log_idx, anchor_idx = self._resolve_index(index)
        anchor_idx = int(anchor_idx + self._head_trim_frames)
        frames = self._get_frames(log_idx)
        if anchor_idx + self._tail_trim_frames >= len(frames):
            raise IndexError(f"Anchor index {anchor_idx} exceeds valid future window in log {log_idx}")
        anchor_frame = frames[anchor_idx]

        history_action = _build_history_action(frames, anchor_idx=anchor_idx, history_num_frames=self.history_num_frames)
        future_action = _build_future_action(
            frames,
            anchor_idx=anchor_idx,
            future_offsets=self.future_offsets,
            mode=self.future_action_mode,
        )
        model_action = np.concatenate([history_action, future_action], axis=0).astype(np.float32, copy=False)

        sample = {
            "observation.state": _build_state_history(frames, anchor_idx=anchor_idx, history_num_frames=self.history_num_frames),
            "future_action": future_action,
            "history_action": history_action,
            "model_action": model_action,
            "token": str(anchor_frame.get("token", "")),
            "map_location": anchor_frame["map_location"],
            "ego_global_pose": _extract_global_pose(anchor_frame).astype(np.float32, copy=False),
            "robotype": self.robot_type,
            "task": self.task,
            "episode_index": np.int64(log_idx),
            "frame_index": np.int64(anchor_idx),
            "log_name": self._log_paths[log_idx].stem if self._log_paths is not None else str(log_idx),
        }
        if self._t5_embedding is not None:
            sample["t5_embedding"] = self._t5_embedding
        front_view_key = "observation.images.cam_front"
        if front_view_key in self.camera_mapping:
            sample["visualization.front_camera_meta"] = _extract_front_camera_meta(
                anchor_frame,
                sensor_name=self.camera_mapping[front_view_key],
            )
        if self.load_images:
            if self._sensor_blobs_dir is None:
                raise RuntimeError("sensor_blobs_dir is not initialized")
            for dataset_key, navsim_sensor in self.camera_mapping.items():
                sample[dataset_key] = _load_rgb_image_sequence(
                    self._sensor_blobs_dir,
                    frames=frames,
                    anchor_idx=anchor_idx,
                    sensor_name=navsim_sensor,
                    frame_offsets=self.image_frame_offsets,
                )
        return sample

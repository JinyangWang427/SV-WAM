import argparse
import csv
import json
import math
import os
import statistics
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image


# Evaluation follows the open-loop nuScenes planning protocol used by ST-P3/VAD:
# compare predicted future ego trajectory against GT future ego poses and compute
# collision against future GT dynamic objects. No simulator or trajectory optimizer
# is applied here.
#
# Reference implementations:
# - ST-P3 evaluate.py / stp3.metrics.PlanningMetric
#   https://github.com/OpenDriveLab/ST-P3
# - VAD planner/metric_stp3.py
#   https://github.com/hustvl/VAD
# - Official nuScenes scene splits
#   https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/utils/splits.py


VIEW_KEYS = [
    "observation.images.cam_left_front",
    "observation.images.cam_front",
    "observation.images.cam_right_front",
    "observation.images.cam_right_rear",
    "observation.images.cam_rear",
    "observation.images.cam_left_rear",
]
CAMERA_CHANNEL_BY_VIEW_KEY = {
    "observation.images.cam_left_front": "CAM_FRONT_LEFT",
    "observation.images.cam_front": "CAM_FRONT",
    "observation.images.cam_right_front": "CAM_FRONT_RIGHT",
    "observation.images.cam_right_rear": "CAM_BACK_RIGHT",
    "observation.images.cam_rear": "CAM_BACK",
    "observation.images.cam_left_rear": "CAM_BACK_LEFT",
}
STATE_NAMES = ["cmd_0_left", "cmd_1_straight", "cmd_2_right", "cmd_3_unknown", "vx", "vy", "ax", "ay"]
COMMAND_NAMES = ["left", "straight", "right", "unknown"]

MINI_TRAIN_SCENES = [
    "scene-0061",
    "scene-0553",
    "scene-0655",
    "scene-0757",
    "scene-0796",
    "scene-1077",
    "scene-1094",
    "scene-1100",
]
MINI_VAL_SCENES = ["scene-0103", "scene-0916"]
VAL_SCENES = [
    "scene-0003",
    "scene-0012",
    "scene-0013",
    "scene-0014",
    "scene-0015",
    "scene-0016",
    "scene-0017",
    "scene-0018",
    "scene-0035",
    "scene-0036",
    "scene-0038",
    "scene-0039",
    "scene-0092",
    "scene-0093",
    "scene-0094",
    "scene-0095",
    "scene-0096",
    "scene-0097",
    "scene-0098",
    "scene-0099",
    "scene-0100",
    "scene-0101",
    "scene-0102",
    "scene-0103",
    "scene-0104",
    "scene-0105",
    "scene-0106",
    "scene-0107",
    "scene-0108",
    "scene-0109",
    "scene-0110",
    "scene-0221",
    "scene-0268",
    "scene-0269",
    "scene-0270",
    "scene-0271",
    "scene-0272",
    "scene-0273",
    "scene-0274",
    "scene-0275",
    "scene-0276",
    "scene-0277",
    "scene-0278",
    "scene-0329",
    "scene-0330",
    "scene-0331",
    "scene-0332",
    "scene-0344",
    "scene-0345",
    "scene-0346",
    "scene-0519",
    "scene-0520",
    "scene-0521",
    "scene-0522",
    "scene-0523",
    "scene-0524",
    "scene-0552",
    "scene-0553",
    "scene-0554",
    "scene-0555",
    "scene-0556",
    "scene-0557",
    "scene-0558",
    "scene-0559",
    "scene-0560",
    "scene-0561",
    "scene-0562",
    "scene-0563",
    "scene-0564",
    "scene-0565",
    "scene-0625",
    "scene-0626",
    "scene-0627",
    "scene-0629",
    "scene-0630",
    "scene-0632",
    "scene-0633",
    "scene-0634",
    "scene-0635",
    "scene-0636",
    "scene-0637",
    "scene-0638",
    "scene-0770",
    "scene-0771",
    "scene-0775",
    "scene-0777",
    "scene-0778",
    "scene-0780",
    "scene-0781",
    "scene-0782",
    "scene-0783",
    "scene-0784",
    "scene-0794",
    "scene-0795",
    "scene-0796",
    "scene-0797",
    "scene-0798",
    "scene-0799",
    "scene-0800",
    "scene-0802",
    "scene-0904",
    "scene-0905",
    "scene-0906",
    "scene-0907",
    "scene-0908",
    "scene-0909",
    "scene-0910",
    "scene-0911",
    "scene-0912",
    "scene-0913",
    "scene-0914",
    "scene-0915",
    "scene-0916",
    "scene-0917",
    "scene-0919",
    "scene-0920",
    "scene-0921",
    "scene-0922",
    "scene-0923",
    "scene-0924",
    "scene-0925",
    "scene-0926",
    "scene-0927",
    "scene-0928",
    "scene-0929",
    "scene-0930",
    "scene-0931",
    "scene-0962",
    "scene-0963",
    "scene-0966",
    "scene-0967",
    "scene-0968",
    "scene-0969",
    "scene-0971",
    "scene-0972",
    "scene-1059",
    "scene-1060",
    "scene-1061",
    "scene-1062",
    "scene-1063",
    "scene-1064",
    "scene-1065",
    "scene-1066",
    "scene-1067",
    "scene-1068",
    "scene-1069",
    "scene-1070",
    "scene-1071",
    "scene-1072",
    "scene-1073",
]


def _is_enabled_path(value: str | None) -> bool:
    if value is None:
        return False
    return str(value).strip().lower() not in {"", "none", "null", "false", "0"}


def _resolve_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name == "bf16":
        return torch.bfloat16
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "fp32":
        return torch.float32
    raise ValueError(f"unknown dtype: {dtype_name}")


def _center_crop_resize_uint8(
    image_hwc: np.ndarray,
    dst_width: int,
    dst_height: int,
    resize_first_width: int | None = None,
    resize_first_height: int | None = None,
) -> np.ndarray:
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as F

    image = Image.fromarray(image_hwc.astype(np.uint8), mode="RGB")
    width, height = image.size
    if resize_first_width is not None and resize_first_height is not None:
        new_width = int(resize_first_width)
        new_height = int(resize_first_height)
    elif float(dst_height) / height < float(dst_width) / width:
        new_height = int(round(float(dst_width) / width * height))
        new_width = int(dst_width)
    else:
        new_height = int(dst_height)
        new_width = int(round(float(dst_height) / height * width))
    crop_x = (new_width - int(dst_width)) // 2
    crop_y = (new_height - int(dst_height)) // 2
    tensor = F.pil_to_tensor(image)
    tensor = F.resize(tensor, (new_height, new_width), InterpolationMode.BILINEAR)
    tensor = F.crop(tensor, crop_y, crop_x, int(dst_height), int(dst_width))
    return tensor.permute(1, 2, 0).contiguous().cpu().numpy().astype(np.uint8)


def build_ref_video_from_sample(
    sample: dict,
    *,
    history_frames: int,
    per_view_width: int,
    per_view_height: int,
    resize_first_width: int | None,
    resize_first_height: int | None,
    view_keys: list[str],
) -> torch.Tensor:
    frames_by_view = []
    for key in view_keys:
        view_frames = np.asarray(sample[key], dtype=np.uint8)
        if int(view_frames.shape[0]) < int(history_frames):
            raise ValueError(f"Expected at least {history_frames} frames for {key}, got {view_frames.shape}")
        proc_frames = [
            _center_crop_resize_uint8(
                frame,
                dst_width=per_view_width,
                dst_height=per_view_height,
                resize_first_width=resize_first_width,
                resize_first_height=resize_first_height,
            )
            for frame in view_frames[-int(history_frames) :]
        ]
        view_arr = np.stack(proc_frames, axis=0)
        frames_by_view.append(torch.from_numpy(view_arr).permute(0, 3, 1, 2).contiguous().float() / 255.0)
    video_tchw = torch.cat(frames_by_view, dim=-1)
    video_bcthw = video_tchw.permute(1, 0, 2, 3).unsqueeze(0).contiguous()
    return video_bcthw * 2.0 - 1.0


def _normalize_angle(angle: float | np.ndarray) -> float | np.ndarray:
    return np.arctan2(np.sin(angle), np.cos(angle))


def _quat_wxyz_to_matrix(q: list[float] | np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    return np.asarray(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _transform_matrix(translation: list[float] | np.ndarray, rotation: list[float] | np.ndarray, inverse: bool = False) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = _quat_wxyz_to_matrix(rotation)
    mat[:3, 3] = np.asarray(translation, dtype=np.float64)[:3]
    if inverse:
        return np.linalg.inv(mat)
    return mat


def _yaw_from_quat_wxyz(q: list[float] | np.ndarray) -> float:
    rot = _quat_wxyz_to_matrix(q)
    return float(math.atan2(rot[1, 0], rot[0, 0]))


def _pose_xy_yaw(ego_pose: dict) -> tuple[np.ndarray, float, np.ndarray]:
    xy = np.asarray(ego_pose["translation"][:2], dtype=np.float64)
    yaw = _yaw_from_quat_wxyz(ego_pose["rotation"])
    rot = _quat_wxyz_to_matrix(ego_pose["rotation"])[:2, :2]
    return xy, yaw, rot


def _transform_global_xy_to_ego(global_xy: np.ndarray, ego_pose: dict) -> np.ndarray:
    ego_xy, _, ego_rot = _pose_xy_yaw(ego_pose)
    return (np.asarray(global_xy, dtype=np.float64) - ego_xy) @ ego_rot


def _relative_pose(anchor_pose: dict, target_pose: dict) -> np.ndarray:
    anchor_xy, anchor_yaw, anchor_rot = _pose_xy_yaw(anchor_pose)
    target_xy, target_yaw, _ = _pose_xy_yaw(target_pose)
    xy = (target_xy - anchor_xy) @ anchor_rot
    yaw = _normalize_angle(target_yaw - anchor_yaw)
    return np.asarray([xy[0], xy[1], yaw], dtype=np.float32)


class LatencyProfiler:
    def __init__(self, enabled: bool, device: torch.device):
        self.enabled = bool(enabled)
        self.device = device
        self.startup_record: dict[str, float | str | int | bool] = {}
        self.sample_records: list[dict[str, float | str | int | bool]] = []
        self._active_record: dict[str, float | str | int | bool] | None = None

    def sync_cuda(self) -> None:
        if self.enabled and self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def add_timing(self, name: str, elapsed_ms: float) -> None:
        if not self.enabled:
            return
        record = self._active_record
        if record is None:
            record = self.startup_record
        record[name] = float(record.get(name, 0.0)) + float(elapsed_ms)

    @contextmanager
    def record_scope(self, record: dict[str, float | str | int | bool]):
        previous = self._active_record
        self._active_record = record
        try:
            yield
        finally:
            self._active_record = previous

    @contextmanager
    def section(self, name: str):
        if not self.enabled:
            yield
            return
        self.sync_cuda()
        start = time.perf_counter()
        try:
            yield
        finally:
            self.sync_cuda()
            self.add_timing(name, (time.perf_counter() - start) * 1000.0)

    def add_sample_record(self, record: dict[str, float | str | int | bool]) -> None:
        if self.enabled:
            self.sample_records.append(record)


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    values = sorted(float(v) for v in values)
    if len(values) == 1:
        return values[0]
    rank = (len(values) - 1) * float(percentile) / 100.0
    lower = int(math.floor(rank))
    upper = int(math.ceil(rank))
    if lower == upper:
        return values[lower]
    weight = rank - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def _write_latency_outputs(
    profiler: LatencyProfiler,
    output_dir: Path,
    *,
    warmup: int,
    metadata: dict[str, object],
) -> None:
    if not profiler.enabled:
        return
    measured = profiler.sample_records[int(warmup) :] if int(warmup) > 0 else profiler.sample_records
    numeric_keys = sorted(
        {
            key
            for record in measured
            for key, value in record.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool) and key not in {"sample_id"}
        }
    )
    sample_ms: dict[str, dict[str, float]] = {}
    for key in numeric_keys:
        values = [float(record[key]) for record in measured if isinstance(record.get(key), (int, float))]
        if values:
            sample_ms[key] = {
                "mean": float(statistics.fmean(values)),
                "median": float(statistics.median(values)),
                "p90": float(_percentile(values, 90.0)),
                "p95": float(_percentile(values, 95.0)),
                "min": float(min(values)),
                "max": float(max(values)),
            }
    trace_path = output_dir / "latency_trace.jsonl"
    with open(trace_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"type": "startup", **profiler.startup_record}, ensure_ascii=False) + "\n")
        for record in profiler.sample_records:
            f.write(json.dumps({"type": "sample", **record}, ensure_ascii=False) + "\n")
    summary = {
        "metadata": metadata,
        "startup_ms": profiler.startup_record,
        "warmup_samples": int(min(max(int(warmup), 0), len(profiler.sample_records))),
        "total_samples": int(len(profiler.sample_records)),
        "measured_samples": int(len(measured)),
        "sample_ms": sample_ms,
    }
    summary_path = output_dir / "latency_trace_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Latency trace: {trace_path}")
    print(f"Latency summary: {summary_path}")
    for key in [
        "end_to_end_total",
        "input_prepare_total",
        "model_input_prepare_total",
        "model_forward_total",
        "pipeline.denoise_loop_total",
        "pipeline.video_decode",
        "action_decode_total",
    ]:
        item = sample_ms.get(key)
        if item:
            print(
                f"[latency] {key}: mean={item['mean']:.2f} ms, "
                f"median={item['median']:.2f} ms, p95={item['p95']:.2f} ms"
            )


class NuScenesLite:
    def __init__(self, dataroot: str | Path, version: str):
        self.dataroot = Path(dataroot)
        self.version = str(version)
        self.table_dir = self.dataroot / self.version
        if not self.table_dir.exists():
            raise FileNotFoundError(f"Missing nuScenes table directory: {self.table_dir}")
        self.scene = self._load_table("scene")
        self.sample = self._load_table("sample")
        self.sample_data = self._load_table("sample_data")
        self.ego_pose = self._load_table("ego_pose")
        self.calibrated_sensor = self._load_table("calibrated_sensor")
        self.sensor = self._load_table("sensor")
        self.sample_annotation = self._load_table("sample_annotation")
        self.instance = self._load_table("instance")
        self.category = self._load_table("category")

        self.scene_by_token = {row["token"]: row for row in self.scene}
        self.sample_by_token = {row["token"]: row for row in self.sample}
        self.ego_pose_by_token = {row["token"]: row for row in self.ego_pose}
        self.calibrated_sensor_by_token = {row["token"]: row for row in self.calibrated_sensor}
        self.sensor_by_token = {row["token"]: row for row in self.sensor}
        self.instance_by_token = {row["token"]: row for row in self.instance}
        self.category_by_token = {row["token"]: row for row in self.category}
        self.sample_data_by_sample_channel: dict[tuple[str, str], dict] = {}
        for row in self.sample_data:
            calibrated = self.calibrated_sensor_by_token[row["calibrated_sensor_token"]]
            sensor = self.sensor_by_token[calibrated["sensor_token"]]
            if not row.get("is_key_frame", False):
                continue
            self.sample_data_by_sample_channel[(row["sample_token"], sensor["channel"])] = row
        self.annotations_by_sample: dict[str, list[dict]] = {}
        for row in self.sample_annotation:
            self.annotations_by_sample.setdefault(row["sample_token"], []).append(row)
        self.scene_tokens_by_name = {row["name"]: self._scene_sample_tokens(row) for row in self.scene}

    def _load_table(self, name: str) -> list[dict]:
        with open(self.table_dir / f"{name}.json", "r", encoding="utf-8") as f:
            return json.load(f)

    def _scene_sample_tokens(self, scene: dict) -> list[str]:
        tokens = []
        token = scene["first_sample_token"]
        while token:
            tokens.append(token)
            token = self.sample_by_token[token]["next"]
        return tokens

    def get_sample_data(self, sample_token: str, channel: str = "LIDAR_TOP") -> dict:
        return self.sample_data_by_sample_channel[(sample_token, channel)]

    def get_ego_pose(self, sample_token: str, channel: str = "LIDAR_TOP") -> dict:
        sample_data = self.get_sample_data(sample_token, channel)
        return self.ego_pose_by_token[sample_data["ego_pose_token"]]

    def get_sensor_global_transform(self, sample_token: str, channel: str = "LIDAR_TOP") -> np.ndarray:
        sample_data = self.get_sample_data(sample_token, channel)
        ego_pose = self.ego_pose_by_token[sample_data["ego_pose_token"]]
        calibrated = self.calibrated_sensor_by_token[sample_data["calibrated_sensor_token"]]
        global_from_ego = _transform_matrix(ego_pose["translation"], ego_pose["rotation"])
        ego_from_sensor = _transform_matrix(calibrated["translation"], calibrated["rotation"])
        return global_from_ego @ ego_from_sensor

    def get_image_path(self, sample_token: str, camera_channel: str) -> Path:
        sample_data = self.sample_data_by_sample_channel[(sample_token, camera_channel)]
        return self.dataroot / sample_data["filename"]

    def get_annotation_category(self, annotation: dict) -> str:
        instance = self.instance_by_token[annotation["instance_token"]]
        return str(self.category_by_token[instance["category_token"]]["name"])


def _split_scene_names(split: str) -> set[str] | None:
    split = str(split)
    if split in {"all", "trainval_all", "mini_all"}:
        return None
    if split == "mini_train":
        return set(MINI_TRAIN_SCENES)
    if split == "mini_val":
        return set(MINI_VAL_SCENES)
    if split == "val":
        return set(VAL_SCENES)
    raise ValueError(f"Unknown split {split!r}. Use all, mini_train, mini_val, or val.")


def build_eval_index(
    nusc: NuScenesLite,
    *,
    split: str,
    history_frames: int,
    future_steps: int,
    max_samples: int | None,
    scene_names: str | None,
    sample_mode: str,
) -> list[dict]:
    allowed = _split_scene_names(split)
    if scene_names:
        explicit = {item.strip() for item in scene_names.split(",") if item.strip()}
        allowed = explicit if allowed is None else allowed & explicit
    records = []
    for scene in nusc.scene:
        scene_name = scene["name"]
        if allowed is not None and scene_name not in allowed:
            continue
        tokens = nusc.scene_tokens_by_name[scene_name]
        if sample_mode == "vad_masked":
            min_anchor = 0
            max_anchor_exclusive = len(tokens)
        elif sample_mode == "strict":
            min_anchor = int(history_frames) - 1
            max_anchor_exclusive = len(tokens) - int(future_steps)
        else:
            raise ValueError(f"Unknown sample_mode: {sample_mode}")
        for anchor_idx in range(min_anchor, max_anchor_exclusive):
            token = tokens[anchor_idx]
            if not all((token, ch) in nusc.sample_data_by_sample_channel for ch in CAMERA_CHANNEL_BY_VIEW_KEY.values()):
                continue
            records.append(
                {
                    "scene_name": scene_name,
                    "scene_token": scene["token"],
                    "sample_token": token,
                    "anchor_index": int(anchor_idx),
                    "tokens": tokens,
                }
            )
            if max_samples is not None and len(records) >= int(max_samples):
                return records
    return records


def _command_from_lidar_future(gt_lidar_future: np.ndarray, future_mask: np.ndarray | None, threshold: float) -> tuple[np.ndarray, str]:
    onehot = np.zeros((4,), dtype=np.float32)
    valid_count = int(np.asarray(future_mask, dtype=bool).sum()) if future_mask is not None else int(len(gt_lidar_future))
    if gt_lidar_future.size == 0 or valid_count <= 0:
        onehot[3] = 1.0
        return onehot, "unknown"
    command_step = min(len(gt_lidar_future), valid_count, 6) - 1
    lateral = float(gt_lidar_future[command_step, 0])
    if lateral >= float(threshold):
        idx = 2
    elif lateral <= -float(threshold):
        idx = 0
    else:
        idx = 1
    onehot[idx] = 1.0
    return onehot, COMMAND_NAMES[idx]


def _history_tokens(tokens: list[str], anchor_index: int, history_frames: int) -> list[str]:
    if not tokens:
        raise ValueError("empty scene token list")
    history = []
    for raw_index in range(int(anchor_index) - int(history_frames) + 1, int(anchor_index) + 1):
        index = min(max(raw_index, 0), len(tokens) - 1)
        history.append(tokens[index])
    return history


def _velocity_at(nusc: NuScenesLite, tokens: list[str], index: int) -> np.ndarray:
    pose = nusc.get_ego_pose(tokens[index])
    if index > 0:
        prev_pose = nusc.get_ego_pose(tokens[index - 1])
        dt = (float(pose["timestamp"]) - float(prev_pose["timestamp"])) / 1e6
        if dt > 1e-4:
            v_global = (
                np.asarray(pose["translation"][:2], dtype=np.float64)
                - np.asarray(prev_pose["translation"][:2], dtype=np.float64)
            ) / dt
            _, _, rot = _pose_xy_yaw(pose)
            return (v_global @ rot).astype(np.float32)
    if index + 1 < len(tokens):
        next_pose = nusc.get_ego_pose(tokens[index + 1])
        dt = (float(next_pose["timestamp"]) - float(pose["timestamp"])) / 1e6
        if dt > 1e-4:
            v_global = (
                np.asarray(next_pose["translation"][:2], dtype=np.float64)
                - np.asarray(pose["translation"][:2], dtype=np.float64)
            ) / dt
            _, _, rot = _pose_xy_yaw(pose)
            return (v_global @ rot).astype(np.float32)
    return np.zeros((2,), dtype=np.float32)


def _acceleration_at(nusc: NuScenesLite, tokens: list[str], index: int) -> np.ndarray:
    if index < 2:
        return np.zeros((2,), dtype=np.float32)
    pose = nusc.get_ego_pose(tokens[index])
    prev = nusc.get_ego_pose(tokens[index - 1])
    prev_prev = nusc.get_ego_pose(tokens[index - 2])
    dt_cur = (float(pose["timestamp"]) - float(prev["timestamp"])) / 1e6
    dt_prev = (float(prev["timestamp"]) - float(prev_prev["timestamp"])) / 1e6
    if dt_cur <= 1e-4 or dt_prev <= 1e-4:
        return np.zeros((2,), dtype=np.float32)
    v_cur_global = (
        np.asarray(pose["translation"][:2], dtype=np.float64)
        - np.asarray(prev["translation"][:2], dtype=np.float64)
    ) / dt_cur
    v_prev_global = (
        np.asarray(prev["translation"][:2], dtype=np.float64)
        - np.asarray(prev_prev["translation"][:2], dtype=np.float64)
    ) / dt_prev
    a_global = (v_cur_global - v_prev_global) / max(dt_cur, 1e-4)
    _, _, rot = _pose_xy_yaw(pose)
    return (a_global @ rot).astype(np.float32)


def build_gt_future(nusc: NuScenesLite, tokens: list[str], anchor_index: int, future_steps: int) -> tuple[np.ndarray, np.ndarray]:
    anchor_pose = nusc.get_ego_pose(tokens[anchor_index])
    future = []
    mask = []
    last_pose = anchor_pose
    for step in range(1, int(future_steps) + 1):
        future_index = int(anchor_index) + step
        if future_index < len(tokens):
            target_pose = nusc.get_ego_pose(tokens[future_index])
            last_pose = target_pose
            mask.append(1.0)
        else:
            target_pose = last_pose
            mask.append(0.0)
        future.append(_relative_pose(anchor_pose, target_pose))
    return (
        np.stack(future, axis=0).astype(np.float32, copy=False),
        np.asarray(mask, dtype=np.float32),
    )


def build_lidar_future_xy(nusc: NuScenesLite, tokens: list[str], anchor_index: int, future_steps: int) -> tuple[np.ndarray, np.ndarray]:
    anchor_sensor = nusc.get_sensor_global_transform(tokens[anchor_index], "LIDAR_TOP")
    sensor_from_global = np.linalg.inv(anchor_sensor)
    future = []
    mask = []
    last_point = np.zeros((2,), dtype=np.float64)
    for step in range(1, int(future_steps) + 1):
        future_index = int(anchor_index) + step
        if future_index < len(tokens):
            target_sensor = nusc.get_sensor_global_transform(tokens[future_index], "LIDAR_TOP")
            point = sensor_from_global @ target_sensor @ np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
            last_point = point[:2]
            mask.append(1.0)
        else:
            mask.append(0.0)
        future.append(last_point.copy())
    return np.asarray(future, dtype=np.float32), np.asarray(mask, dtype=np.float32)


def build_state_history(
    nusc: NuScenesLite,
    tokens: list[str],
    anchor_index: int,
    history_frames: int,
    command: np.ndarray,
) -> np.ndarray:
    states = []
    start = int(anchor_index) - int(history_frames) + 1
    for raw_idx in range(start, int(anchor_index) + 1):
        idx = min(max(raw_idx, 0), len(tokens) - 1)
        velocity = _velocity_at(nusc, tokens, idx)
        acceleration = _acceleration_at(nusc, tokens, idx)
        states.append(np.concatenate([command, velocity[:2], acceleration[:2]], axis=0))
    return np.stack(states, axis=0).astype(np.float32, copy=False)


def load_model_sample(
    nusc: NuScenesLite,
    record: dict,
    *,
    history_frames: int,
    future_action_tokens: int,
    command_threshold: float,
) -> tuple[dict, np.ndarray, str]:
    tokens = record["tokens"]
    anchor_index = int(record["anchor_index"])
    gt_future, future_mask = build_gt_future(nusc, tokens, anchor_index, future_action_tokens)
    gt_lidar_future, _ = build_lidar_future_xy(nusc, tokens, anchor_index, future_action_tokens)
    command, command_name = _command_from_lidar_future(gt_lidar_future, future_mask, threshold=command_threshold)
    state = build_state_history(nusc, tokens, anchor_index, history_frames, command)
    view_arrays = {}
    history_tokens = _history_tokens(tokens, anchor_index, history_frames)
    for view_key, channel in CAMERA_CHANNEL_BY_VIEW_KEY.items():
        frames = []
        for token in history_tokens:
            image_path = nusc.get_image_path(token, channel)
            frames.append(np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8))
        view_arrays[view_key] = np.stack(frames, axis=0)
    sample = {**view_arrays, "observation.state": state}
    return sample, gt_future, future_mask, command_name


def _box_polygon(center_xy: np.ndarray, yaw: float, width: float, length: float, center_forward_offset: float = 0.0) -> np.ndarray:
    half_l = float(length) / 2.0
    half_w = float(width) / 2.0
    local = np.asarray(
        [
            [-half_l + center_forward_offset, half_w],
            [half_l + center_forward_offset, half_w],
            [half_l + center_forward_offset, -half_w],
            [-half_l + center_forward_offset, -half_w],
        ],
        dtype=np.float64,
    )
    c = math.cos(float(yaw))
    s = math.sin(float(yaw))
    rot = np.asarray([[c, -s], [s, c]], dtype=np.float64)
    return local @ rot.T + np.asarray(center_xy, dtype=np.float64)


def _polygon_intersects(poly_a: np.ndarray, poly_b: np.ndarray) -> bool:
    for poly in (poly_a, poly_b):
        for i in range(poly.shape[0]):
            edge = poly[(i + 1) % poly.shape[0]] - poly[i]
            axis = np.asarray([-edge[1], edge[0]], dtype=np.float64)
            norm = np.linalg.norm(axis)
            if norm <= 1e-9:
                continue
            axis = axis / norm
            proj_a = poly_a @ axis
            proj_b = poly_b @ axis
            if float(proj_a.max()) < float(proj_b.min()) or float(proj_b.max()) < float(proj_a.min()):
                return False
    return True


def future_object_polygons(
    nusc: NuScenesLite,
    tokens: list[str],
    anchor_index: int,
    future_steps: int,
    *,
    categories: set[str],
) -> list[list[np.ndarray]]:
    anchor_pose = nusc.get_ego_pose(tokens[anchor_index])
    _, anchor_yaw, _ = _pose_xy_yaw(anchor_pose)
    out: list[list[np.ndarray]] = []
    for step in range(1, int(future_steps) + 1):
        if anchor_index + step >= len(tokens):
            out.append([])
            continue
        sample_token = tokens[anchor_index + step]
        polygons = []
        for ann in nusc.annotations_by_sample.get(sample_token, []):
            category = nusc.get_annotation_category(ann)
            if not any(category.startswith(prefix) for prefix in categories):
                continue
            center = _transform_global_xy_to_ego(np.asarray(ann["translation"][:2], dtype=np.float64), anchor_pose)
            obj_yaw = _yaw_from_quat_wxyz(ann["rotation"])
            yaw = _normalize_angle(obj_yaw - anchor_yaw)
            width, length = float(ann["size"][0]), float(ann["size"][1])
            polygons.append(_box_polygon(center, yaw, width=width, length=length))
        out.append(polygons)
    return out


def compute_collision_steps(
    pred: np.ndarray,
    object_polygons: list[list[np.ndarray]],
    *,
    ego_width: float,
    ego_length: float,
    ego_center_forward_offset: float,
) -> np.ndarray:
    steps = min(len(pred), len(object_polygons))
    collisions = np.zeros((steps,), dtype=np.float32)
    for step in range(steps):
        ego_poly = _box_polygon(
            pred[step, :2],
            float(pred[step, 2]) if pred.shape[1] > 2 else 0.0,
            width=ego_width,
            length=ego_length,
            center_forward_offset=ego_center_forward_offset,
        )
        for obj_poly in object_polygons[step]:
            if _polygon_intersects(ego_poly, obj_poly):
                collisions[step] = 1.0
                break
    return collisions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", type=str, default=os.environ.get("NUSCENES_ROOT", "data/nuscenes-mini"))
    parser.add_argument("--version", type=str, default="v1.0-mini")
    parser.add_argument("--split", type=str, default="mini_val")
    parser.add_argument("--scene_names", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument(
        "--sample_mode",
        type=str,
        default="vad_masked",
        choices=["vad_masked", "strict"],
        help="vad_masked keeps all split keyframes and masks missing future; strict drops frames without full history/future.",
    )
    parser.add_argument(
        "--metric_mask_mode",
        type=str,
        default="vad_full_3s",
        choices=["vad_full_3s", "per_horizon"],
        help="vad_full_3s follows VAD/UniAD style by requiring full 3s future for all planning horizons.",
    )
    parser.add_argument("--dry_run_gt", action="store_true", help="Use GT future as prediction to validate data/metrics only.")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--model_id", type=str, default=os.environ.get("WAN_MODEL_ID"))
    parser.add_argument("--transformer_path", type=str, default=None)
    parser.add_argument("--stats_path", type=str, default=os.environ.get("SVWAM_STATS_PATH"))
    parser.add_argument("--t5_embedding_path", type=str, default=os.environ.get("SVWAM_T5_EMBEDDING_PATH"))
    parser.add_argument("--per_view_width", type=int, default=448)
    parser.add_argument("--per_view_height", type=int, default=224)
    parser.add_argument("--resize_first_width", type=int, default=455)
    parser.add_argument("--resize_first_height", type=int, default=256)
    parser.add_argument("--history_frames", type=int, default=4)
    parser.add_argument("--future_action_tokens", type=int, default=12)
    parser.add_argument("--eval_future_steps", type=int, default=6)
    parser.add_argument("--action_chunk", type=int, default=12)
    parser.add_argument("--num_frames", type=int, default=12)
    parser.add_argument("--num_inference_steps", type=int, default=5)
    parser.add_argument("--guidance_scale", type=float, default=0.0)
    parser.add_argument("--norm_mode", type=str, default="epona_relative", choices=["minmax", "zscore", "diffusiondrive_ego", "epona_relative"])
    parser.add_argument("--state_norm_mode", type=str, default="minmax", choices=["none", "minmax", "zscore", "diffusiondrive_ego"])
    parser.add_argument("--state_dim", type=int, default=8)
    parser.add_argument("--action_dim", type=int, default=3)
    parser.add_argument("--front_view_index", type=int, default=1)
    parser.add_argument("--return_images", action="store_true")
    parser.add_argument("--use_action_prefix_cache", action="store_true")
    parser.add_argument(
        "--command_lateral_threshold",
        type=float,
        default=2.0,
        help="VAD/PWM command threshold in LIDAR_TOP x: x>=threshold right, x<=-threshold left, otherwise straight.",
    )
    parser.add_argument("--ego_width", type=float, default=1.85)
    parser.add_argument("--ego_length", type=float, default=4.084)
    parser.add_argument("--ego_center_forward_offset", type=float, default=0.5)
    parser.add_argument("--collision_category_prefixes", type=str, default="vehicle,human.pedestrian")
    parser.add_argument("--output_dir", type=str, default=os.environ.get("SVWAM_NUSCENES_OUTPUT_DIR", "outputs/nuscenes_svwam_eval"))
    parser.add_argument("--profile_latency", action="store_true")
    parser.add_argument("--profile_warmup", type=int, default=2)
    parser.add_argument("--save_debug_samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1234)
    return parser


def _load_t5_embedding(path: str, pad_t5_embedding_fn) -> torch.Tensor:
    t5_embedding = torch.load(path, map_location="cpu")
    if isinstance(t5_embedding, dict):
        if "t5_embedding" in t5_embedding:
            t5_embedding = t5_embedding["t5_embedding"]
        elif "prompt_embeds" in t5_embedding:
            t5_embedding = t5_embedding["prompt_embeds"]
        else:
            t5_embedding = next(iter(t5_embedding.values()))
    if not isinstance(t5_embedding, torch.Tensor):
        t5_embedding = torch.as_tensor(t5_embedding)
    return pad_t5_embedding_fn(t5_embedding.to(dtype=torch.float32), target_len=64)


def build_pipeline(args, device: torch.device, dtype: torch.dtype, profiler: LatencyProfiler):
    from diffusers.models import AutoencoderKLWan
    from diffusers.schedulers import FlowMatchEulerDiscreteScheduler

    from svwam.models.transformer_wa_casual import CasualWorldActionTransformer
    from svwam.pipeline.utils import (
        accumulate_relative_pose_sequence,
        denormalize_action,
        extract_normalization_tensors,
        load_stats,
        normalize_state,
        pad_t5_embedding,
    )
    from svwam.pipeline.wa_pipeline import WAPipeline

    wam_utils = {
        "accumulate_relative_pose_sequence": accumulate_relative_pose_sequence,
        "denormalize_action": denormalize_action,
        "normalize_state": normalize_state,
    }
    with profiler.record_scope(profiler.startup_record):
        with profiler.section("startup.load_stats_json"):
            stats = load_stats(args.stats_path)
        with profiler.section("startup.extract_norm_tensors"):
            norm_tensors = extract_normalization_tensors(stats, device=device, state_dim=args.state_dim, action_dim=args.action_dim)
        with profiler.section("startup.load_t5_embedding"):
            t5_embedding = _load_t5_embedding(args.t5_embedding_path, pad_t5_embedding)
        with profiler.section("startup.load_vae"):
            vae = AutoencoderKLWan.from_pretrained(args.model_id, subfolder="vae", torch_dtype=torch.bfloat16)
            vae.eval()
            vae.requires_grad_(False)
        with profiler.section("startup.load_transformer"):
            transformer = CasualWorldActionTransformer.from_pretrained(str(args.transformer_path)).to(dtype).eval()
            transformer.requires_grad_(False)
        with profiler.section("startup.build_scheduler"):
            scheduler = FlowMatchEulerDiscreteScheduler(shift=5.0)
    use_geometry_latent = False
    with profiler.record_scope(profiler.startup_record):
        with profiler.section("startup.build_pipeline"):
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
        with profiler.section("startup.pipeline_to_device"):
            pipe.to(device)
            if hasattr(pipe, "set_progress_bar_config"):
                pipe.set_progress_bar_config(disable=True)
    return pipe, norm_tensors, t5_embedding, use_geometry_latent, wam_utils


def summarize_metrics(
    l2_errors: np.ndarray,
    collisions: np.ndarray,
    masks: np.ndarray,
    eval_steps: list[int],
    *,
    metric_mask_mode: str,
) -> dict[str, float]:
    summary: dict[str, float] = {"num_samples": int(l2_errors.shape[0])}
    if l2_errors.size == 0:
        return summary
    max_eval_step = max(eval_steps)
    if metric_mask_mode == "vad_full_3s":
        base_valid = masks[:, :max_eval_step].all(axis=1)
    elif metric_mask_mode == "per_horizon":
        base_valid = None
    else:
        raise ValueError(f"Unknown metric_mask_mode: {metric_mask_mode}")
    for steps in eval_steps:
        sec = steps / 2.0
        label = f"{sec:g}s"
        step_count = min(int(steps), l2_errors.shape[1])
        valid = masks[:, :step_count].all(axis=1) if base_valid is None else base_valid
        summary[f"valid_samples_{label}"] = int(valid.sum())
        if not np.any(valid):
            summary[f"l2_cum_{label}_m"] = 0.0
            summary[f"l2_endpoint_{label}_m"] = 0.0
            summary[f"collision_cum_{label}_pct"] = 0.0
            summary[f"collision_endpoint_{label}_pct"] = 0.0
            continue
        summary[f"l2_cum_{label}_m"] = float(l2_errors[valid, :step_count].mean())
        summary[f"l2_endpoint_{label}_m"] = float(l2_errors[valid, step_count - 1].mean())
        summary[f"collision_cum_{label}_pct"] = float(collisions[valid, :step_count].mean() * 100.0)
        summary[f"collision_endpoint_{label}_pct"] = float(collisions[valid, step_count - 1].mean() * 100.0)
    summary["l2_cum_avg_m"] = float(np.mean([summary[f"l2_cum_{s / 2.0:g}s_m"] for s in eval_steps]))
    summary["collision_cum_avg_pct"] = float(np.mean([summary[f"collision_cum_{s / 2.0:g}s_pct"] for s in eval_steps]))
    summary["l2_endpoint_avg_m"] = float(np.mean([summary[f"l2_endpoint_{s / 2.0:g}s_m"] for s in eval_steps]))
    summary["collision_endpoint_avg_pct"] = float(
        np.mean([summary[f"collision_endpoint_{s / 2.0:g}s_pct"] for s in eval_steps])
    )
    return summary


def run_eval(args) -> Path:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    dtype = _resolve_dtype(args.dtype)
    profiler = LatencyProfiler(bool(args.profile_latency), device)
    eval_future_steps = int(args.eval_future_steps)
    future_action_tokens = max(int(args.future_action_tokens), eval_future_steps)
    eval_steps = [2, 4, 6]
    eval_steps = [step for step in eval_steps if step <= eval_future_steps]
    if not eval_steps:
        raise ValueError("--eval_future_steps must be at least 2 for 1s metrics")

    with profiler.record_scope(profiler.startup_record):
        with profiler.section("startup.load_nuscenes_tables"):
            nusc = NuScenesLite(args.dataroot, args.version)
        with profiler.section("startup.build_eval_index"):
            eval_records = build_eval_index(
                nusc,
                split=args.split,
                history_frames=args.history_frames,
                future_steps=future_action_tokens,
                max_samples=args.max_samples,
                scene_names=args.scene_names,
                sample_mode=args.sample_mode,
            )
    if not eval_records:
        raise RuntimeError("No valid evaluation samples found")
    print(f"Loaded {len(eval_records)} evaluation samples from {args.dataroot}/{args.version} split={args.split}")

    pipe = None
    norm_tensors = None
    t5_embedding = None
    wam_utils = None
    use_geometry_latent = False
    if not args.dry_run_gt:
        if not _is_enabled_path(args.transformer_path):
            raise ValueError("--transformer_path is required unless --dry_run_gt is set")
        pipe, norm_tensors, t5_embedding, use_geometry_latent, wam_utils = build_pipeline(args, device, dtype, profiler)

    result_rows = []
    debug_rows = []
    l2_errors = []
    collision_steps_all = []
    eval_masks_all = []
    normalized_state_values = []
    raw_state_values = []
    collision_prefixes = {item.strip() for item in args.collision_category_prefixes.split(",") if item.strip()}

    for sample_id, record in enumerate(eval_records):
        sample_record: dict[str, float | str | int | bool] = {
            "sample_id": int(sample_id),
            "dry_run_gt": bool(args.dry_run_gt),
            "return_images": bool(args.return_images),
            "use_action_prefix_cache": bool(args.use_action_prefix_cache),
        }
        profiler._active_record = sample_record
        profiler.sync_cuda()
        total_start = time.perf_counter()
        input_start = total_start
        tokens = record["tokens"]
        anchor_index = int(record["anchor_index"])

        with profiler.section("sample_prepare"):
            sample, gt_future, future_mask, command_name = load_model_sample(
                nusc,
                record,
                history_frames=args.history_frames,
                future_action_tokens=future_action_tokens,
                command_threshold=args.command_lateral_threshold,
            )
        raw_state_values.append(sample["observation.state"])

        if args.dry_run_gt:
            pred_action = gt_future[:future_action_tokens].copy()
        else:
            assert pipe is not None and norm_tensors is not None and t5_embedding is not None and wam_utils is not None
            with profiler.section("build_ref_video"):
                ref_video = build_ref_video_from_sample(
                    sample,
                    history_frames=args.history_frames,
                    per_view_width=args.per_view_width,
                    per_view_height=args.per_view_height,
                    resize_first_width=args.resize_first_width,
                    resize_first_height=args.resize_first_height,
                    view_keys=VIEW_KEYS,
                )
            with profiler.section("build_state_history"):
                state = torch.as_tensor(sample["observation.state"], dtype=torch.float32)
            with profiler.section("normalize_state"):
                norm_state = wam_utils["normalize_state"](state.to(device=device), norm_tensors, mode=args.state_norm_mode).to(
                    device=device, dtype=dtype
                )
                normalized_state_values.append(norm_state.detach().float().cpu().numpy())
            with profiler.section("input_to_device"):
                ref_video_device = ref_video.to(device=device, dtype=torch.float32)
                prompt_embeds_device = t5_embedding.unsqueeze(0).to(device=device, dtype=torch.float32)
            sample_record["model_input_prepare_total"] = float(
                sum(
                    float(sample_record.get(key, 0.0))
                    for key in ["build_ref_video", "build_state_history", "normalize_state", "input_to_device"]
                )
            )
            sample_record["input_prepare_total"] = (time.perf_counter() - input_start) * 1000.0
            generator = torch.Generator(device=device).manual_seed(int(args.seed) + sample_id)
            with profiler.section("model_forward_total"):
                with torch.inference_mode():
                    _, pred_action_norm = pipe(
                        image=ref_video_device,
                        action_chunk=args.action_chunk,
                        state=norm_state,
                        height=args.per_view_height,
                        width=args.per_view_width * len(VIEW_KEYS),
                        num_frames=args.num_frames,
                        guidance_scale=args.guidance_scale,
                        num_inference_steps=args.num_inference_steps,
                        action_only=not args.return_images,
                        return_dict=False,
                        prompt_embeds=prompt_embeds_device,
                        generator=generator,
                        history_action_tokens=0,
                        clean_prefix_frames=args.history_frames,
                        profile=profiler,
                        use_action_prefix_cache=bool(args.use_action_prefix_cache),
                    )
            with profiler.section("action_decode_total"):
                pred_action_t = wam_utils["denormalize_action"](pred_action_norm[0].float(), norm_tensors, mode=args.norm_mode)
                pred_action_t = pred_action_t[:future_action_tokens]
                if args.norm_mode == "epona_relative":
                    pred_action_t = wam_utils["accumulate_relative_pose_sequence"](pred_action_t)
                pred_action = pred_action_t.detach().cpu().numpy().astype(np.float32, copy=False)

        with profiler.section("metrics_total"):
            pred_eval = pred_action[:eval_future_steps]
            gt_eval = gt_future[:eval_future_steps]
            eval_mask = future_mask[:eval_future_steps].astype(bool, copy=False)
            step_l2 = np.linalg.norm(pred_eval[:, :2] - gt_eval[:, :2], axis=1).astype(np.float32)
            object_polygons = future_object_polygons(
                nusc,
                tokens,
                anchor_index,
                eval_future_steps,
                categories=collision_prefixes,
            )
            step_collision = compute_collision_steps(
                pred_eval,
                object_polygons,
                ego_width=float(args.ego_width),
                ego_length=float(args.ego_length),
                ego_center_forward_offset=float(args.ego_center_forward_offset),
            )
        l2_errors.append(step_l2)
        collision_steps_all.append(step_collision)
        eval_masks_all.append(eval_mask)

        row = {
            "sample_id": int(sample_id),
            "scene_name": record["scene_name"],
            "sample_token": record["sample_token"],
            "anchor_index": int(anchor_index),
            "command": command_name,
            "eval_mask": json.dumps(eval_mask.astype(int).tolist()),
            "pred": json.dumps(pred_eval.tolist()),
            "gt": json.dumps(gt_eval.tolist()),
        }
        for idx in range(eval_future_steps):
            row[f"l2_step_{idx + 1}"] = float(step_l2[idx])
            row[f"collision_step_{idx + 1}"] = int(step_collision[idx])
        result_rows.append(row)

        if sample_id < int(args.save_debug_samples):
            history_tokens = _history_tokens(tokens, anchor_index, int(args.history_frames))
            for rel_idx, (token, state_row) in enumerate(zip(history_tokens, sample["observation.state"])):
                debug_rows.append(
                    {
                        "sample_id": int(sample_id),
                        "scene_name": record["scene_name"],
                        "sample_token": record["sample_token"],
                        "history_rel_index": int(rel_idx - int(args.history_frames) + 1),
                        "history_token": token,
                        "command": command_name,
                        **{STATE_NAMES[i]: float(state_row[i]) for i in range(min(len(STATE_NAMES), len(state_row)))},
                        "gt_future": json.dumps(gt_future[:eval_future_steps].tolist()),
                    }
                )
        profiler.sync_cuda()
        sample_record["end_to_end_total"] = (time.perf_counter() - total_start) * 1000.0
        if args.dry_run_gt:
            sample_record["input_prepare_total"] = (time.perf_counter() - input_start) * 1000.0
        profiler.add_sample_record(sample_record)
        profiler._active_record = None
        if (sample_id + 1) % 25 == 0 or sample_id + 1 == len(eval_records):
            print(f"[{sample_id + 1}/{len(eval_records)}] scene={record['scene_name']} sample={record['sample_token']}")

    l2_array = np.stack(l2_errors, axis=0) if l2_errors else np.zeros((0, eval_future_steps), dtype=np.float32)
    collision_array = (
        np.stack(collision_steps_all, axis=0) if collision_steps_all else np.zeros((0, eval_future_steps), dtype=np.float32)
    )
    mask_array = np.stack(eval_masks_all, axis=0) if eval_masks_all else np.zeros((0, eval_future_steps), dtype=bool)
    summary = summarize_metrics(
        l2_array,
        collision_array,
        mask_array,
        eval_steps,
        metric_mask_mode=args.metric_mask_mode,
    )
    raw_state_array = np.concatenate(raw_state_values, axis=0) if raw_state_values else np.zeros((0, args.state_dim), dtype=np.float32)
    state_diag = {
        "raw_state_min": raw_state_array.min(axis=0).tolist() if raw_state_array.size else [],
        "raw_state_max": raw_state_array.max(axis=0).tolist() if raw_state_array.size else [],
        "raw_state_mean": raw_state_array.mean(axis=0).tolist() if raw_state_array.size else [],
        "state_names": STATE_NAMES[: int(args.state_dim)],
    }
    if normalized_state_values:
        norm_state_array = np.concatenate(normalized_state_values, axis=0)
        continuous = norm_state_array[:, 4:]
        state_diag.update(
            {
                "normalized_state_min": norm_state_array.min(axis=0).tolist(),
                "normalized_state_max": norm_state_array.max(axis=0).tolist(),
                "normalized_continuous_clip_rate": float(np.mean(np.abs(continuous) >= 0.999)) if continuous.size else 0.0,
            }
        )
    summary["state_diagnostics"] = state_diag
    summary["config"] = {
        "dataroot": str(args.dataroot),
        "version": str(args.version),
        "split": str(args.split),
        "history_frames": int(args.history_frames),
        "future_action_tokens": int(future_action_tokens),
        "eval_future_steps": int(eval_future_steps),
        "dry_run_gt": bool(args.dry_run_gt),
        "sample_mode": str(args.sample_mode),
        "metric_mask_mode": str(args.metric_mask_mode),
        "transformer_path": str(args.transformer_path),
        "norm_mode": str(args.norm_mode),
        "state_norm_mode": str(args.state_norm_mode),
        "command_source_frame": "LIDAR_TOP",
        "command_lateral_threshold": float(args.command_lateral_threshold),
        "command_mapping": "VAD/PWM 3-class decision mapped to NAVSIM 4-slot order: left, straight, right, unknown",
        "return_images": bool(args.return_images),
        "use_geometry_latent": bool(use_geometry_latent),
        "use_action_prefix_cache": bool(args.use_action_prefix_cache),
        "collision_category_prefixes": sorted(collision_prefixes),
    }

    results_csv = output_dir / "per_sample_metrics.csv"
    if result_rows:
        with open(results_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(result_rows[0].keys()))
            writer.writeheader()
            writer.writerows(result_rows)
    debug_csv = output_dir / "ego_status_debug.csv"
    if debug_rows:
        with open(debug_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(debug_rows[0].keys()))
            writer.writeheader()
            writer.writerows(debug_rows)
    summary_json = output_dir / "summary.json"
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    _write_latency_outputs(
        profiler,
        output_dir,
        warmup=int(args.profile_warmup),
        metadata=summary["config"],
    )
    print(f"Results CSV: {results_csv}")
    print(f"Ego status debug CSV: {debug_csv}")
    print(f"Summary JSON: {summary_json}")
    print(
        "nuScenes planning summary: "
        f"L2(avg cum)={summary.get('l2_cum_avg_m', 0.0):.4f} m, "
        f"Collision(avg cum)={summary.get('collision_cum_avg_pct', 0.0):.4f}%"
    )
    return output_dir


def main() -> None:
    args = build_parser().parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()

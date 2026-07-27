import argparse
import csv
import importlib
import json
import os
import pickle
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import _eval_nuscenes_wam_base as base  # noqa: E402


PWM_COMMAND_TO_NAVSIM = {
    0: (0, "left"),
    1: (2, "right"),
    2: (1, "straight"),
}


def _install_nuscenes_quaternion_stub() -> None:
    if "nuscenes.eval.common.utils" in sys.modules:
        return
    nuscenes_mod = types.ModuleType("nuscenes")
    eval_mod = types.ModuleType("nuscenes.eval")
    common_mod = types.ModuleType("nuscenes.eval.common")
    utils_mod = types.ModuleType("nuscenes.eval.common.utils")

    class Quaternion:  # pragma: no cover - import shim only.
        pass

    utils_mod.Quaternion = Quaternion
    sys.modules.setdefault("nuscenes", nuscenes_mod)
    sys.modules.setdefault("nuscenes.eval", eval_mod)
    sys.modules.setdefault("nuscenes.eval.common", common_mod)
    sys.modules.setdefault("nuscenes.eval.common.utils", utils_mod)


def _load_pwm_infos(path: str | Path) -> list[dict]:
    with open(path, "rb") as f:
        data = pickle.load(f)
    infos = data["infos"] if isinstance(data, dict) and "infos" in data else data
    return list(infos)


def _command_vec_from_pwm(command_id: int) -> tuple[np.ndarray, str]:
    onehot = np.zeros((4,), dtype=np.float32)
    idx, name = PWM_COMMAND_TO_NAVSIM.get(int(command_id), (3, "unknown"))
    onehot[idx] = 1.0
    return onehot, name


def _load_pwm_filter_ids(path: str | Path) -> set[int]:
    """Collect PWM evaluator ids (= pkl info index) from an OmniDrive plan_val filter json.

    Each top-level entry is [conv_list]; the planning turn conv_list[-2] carries the
    integer ``id`` that equals the index into the val pkl ``infos`` (i.e. our ``pwm_id``).
    The 1s_to_19s json yields 5414 ids; 1s_to_20s yields 5719.
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    ids: set[int] = set()
    for entry in data:
        ids.add(int(entry[0][-2]["id"]))
    return ids


def _select_pwm_infos(
    infos: list[dict],
    *,
    frame_idx_min: int,
    max_samples: int | None,
    scene_names: str | None,
    allowed_ids: set[int] | None = None,
) -> list[tuple[int, dict]]:
    allowed_scenes = None
    if scene_names:
        allowed_scenes = {item.strip() for item in scene_names.split(",") if item.strip()}
    selected = []
    for pwm_id, info in enumerate(infos):
        if int(info.get("frame_idx", 0)) < int(frame_idx_min):
            continue
        if allowed_ids is not None and int(pwm_id) not in allowed_ids:
            continue
        if allowed_scenes is not None and str(info.get("scene_name", "")) not in allowed_scenes:
            continue
        selected.append((int(pwm_id), info))
        if max_samples is not None and len(selected) >= int(max_samples):
            break
    return selected


def _build_sample_from_pwm_info(
    nusc: base.NuScenesLite,
    info: dict,
    *,
    history_frames: int,
    no_command: bool = False,
) -> tuple[dict, list[str], int, str]:
    sample_token = str(info["token"])
    scene_name = str(info["scene_name"])
    tokens = nusc.scene_tokens_by_name[scene_name]
    anchor_index = tokens.index(sample_token)
    command_vec, command_name = _command_vec_from_pwm(int(info["gt_planning_command"]))
    if no_command:
        command_vec = np.zeros((4,), dtype=np.float32)
        command_name = "none"
    state = base.build_state_history(nusc, tokens, anchor_index, history_frames, command_vec)

    view_arrays = {}
    history_tokens = base._history_tokens(tokens, anchor_index, history_frames)
    for view_key, channel in base.CAMERA_CHANNEL_BY_VIEW_KEY.items():
        frames = []
        for token in history_tokens:
            image_path = nusc.get_image_path(token, channel)
            frames.append(np.asarray(Image.open(image_path).convert("RGB"), dtype=np.uint8))
        view_arrays[view_key] = np.stack(frames, axis=0)
    sample = {**view_arrays, "observation.state": state}
    return sample, tokens, anchor_index, command_name


def _draw_polyline(draw: ImageDraw.ImageDraw, points: np.ndarray, color: tuple[int, int, int], origin: tuple[int, int], scale: float) -> None:
    if points.size == 0:
        return
    pixels = []
    ox, oy = origin
    for x, y in np.asarray(points, dtype=np.float64):
        px = ox + float(y) * scale
        py = oy - float(x) * scale
        pixels.append((px, py))
    if len(pixels) >= 2:
        draw.line(pixels, fill=color, width=4)
    for px, py in pixels:
        r = 4
        draw.ellipse((px - r, py - r, px + r, py + r), fill=color)


def _save_visualization(
    output_path: Path,
    sample: dict,
    pred: np.ndarray,
    gt: np.ndarray,
    mask: np.ndarray,
    *,
    title: str,
) -> None:
    front = sample["observation.images.cam_front"][-1]
    front_img = Image.fromarray(front, mode="RGB").resize((640, 360))
    bev = Image.new("RGB", (640, 640), (245, 245, 245))
    draw = ImageDraw.Draw(bev)
    origin = (320, 560)
    scale = 14.0
    for meter in range(0, 41, 10):
        y = origin[1] - meter * scale
        draw.line((0, y, 640, y), fill=(220, 220, 220), width=1)
        draw.text((8, y - 12), f"{meter}m", fill=(120, 120, 120))
    draw.line((origin[0], 0, origin[0], 640), fill=(210, 210, 210), width=1)
    draw.polygon(
        [(origin[0], origin[1] - 12), (origin[0] - 8, origin[1] + 10), (origin[0] + 8, origin[1] + 10)],
        fill=(30, 30, 30),
    )
    valid = np.asarray(mask, dtype=bool)
    _draw_polyline(draw, gt[valid, :2], (40, 160, 80), origin, scale)
    _draw_polyline(draw, pred[valid, :2], (220, 60, 50), origin, scale)
    draw.rectangle((12, 12, 628, 74), fill=(255, 255, 255), outline=(210, 210, 210))
    draw.text((24, 22), title, fill=(0, 0, 0))
    draw.text((24, 48), "green=PWM GT, red=SV-WAM pred", fill=(40, 40, 40))

    canvas = Image.new("RGB", (1280, 640), (255, 255, 255))
    canvas.paste(front_img, (0, 0))
    canvas.paste(bev, (640, 0))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = base.build_parser()
    parser.description = "Run SV-WAM on nuScenes and evaluate directly with PWM Planning_Evaluator_mask."
    parser.add_argument("--pwm_anno_path", default=os.environ.get("PWM_ANNO_PATH"))
    parser.add_argument("--pwm_root", default=os.environ.get("PWM_ROOT"))
    parser.add_argument("--pwm_frame_idx_min", type=int, default=2)
    parser.add_argument("--visualize_samples", type=int, default=0)
    parser.add_argument(
        "--pwm_filter_json_path",
        default=None,
        help="Optional OmniDrive plan_val_filter json (e.g. 1s_to_19s -> 5414) to restrict the evaluated sample set to PWM official ids.",
    )
    parser.add_argument(
        "--no_command",
        action="store_true",
        help="Ablation: zero the 4-dim NAVSIM driving command one-hot (mirror PWM add_cmd=false / no high-level command).",
    )
    return parser


def run_eval(args) -> Path:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    dtype = base._resolve_dtype(args.dtype)
    profiler = base.LatencyProfiler(bool(args.profile_latency), device)
    eval_future_steps = int(args.eval_future_steps)
    future_action_tokens = max(int(args.future_action_tokens), eval_future_steps)

    with profiler.record_scope(profiler.startup_record):
        with profiler.section("startup.load_pwm_annos"):
            pwm_infos = _load_pwm_infos(args.pwm_anno_path)
        with profiler.section("startup.load_nuscenes_tables"):
            nusc = base.NuScenesLite(args.dataroot, args.version)
        allowed_ids = None
        if getattr(args, "pwm_filter_json_path", None):
            allowed_ids = _load_pwm_filter_ids(args.pwm_filter_json_path)
        with profiler.section("startup.select_pwm_infos"):
            eval_records = _select_pwm_infos(
                pwm_infos,
                frame_idx_min=int(args.pwm_frame_idx_min),
                max_samples=args.max_samples,
                scene_names=args.scene_names,
                allowed_ids=allowed_ids,
            )
    if not eval_records:
        raise RuntimeError("No PWM evaluation samples found")
    print(
        f"Loaded {len(eval_records)} PWM samples from {args.pwm_anno_path} "
        f"(frame_idx >= {int(args.pwm_frame_idx_min)})"
    )

    pipe = None
    norm_tensors = None
    t5_embedding = None
    wam_utils = None
    use_geometry_latent = False
    if not args.dry_run_gt:
        if not base._is_enabled_path(args.transformer_path):
            raise ValueError("--transformer_path is required unless --dry_run_gt is set")
        pipe, norm_tensors, t5_embedding, use_geometry_latent, wam_utils = base.build_pipeline(args, device, dtype, profiler)

    logs = []
    prediction_rows = []
    debug_rows = []
    raw_state_values = []
    normalized_state_values = []
    valid_counts = np.zeros((eval_future_steps, 2), dtype=np.float64)
    vis_dir = output_dir / "visualizations"

    for sample_id, (pwm_id, info) in enumerate(eval_records):
        sample_record: dict[str, float | str | int | bool] = {
            "sample_id": int(sample_id),
            "pwm_id": int(pwm_id),
            "dry_run_gt": bool(args.dry_run_gt),
            "return_images": bool(args.return_images),
            "use_action_prefix_cache": bool(args.use_action_prefix_cache),
        }
        profiler._active_record = sample_record
        profiler.sync_cuda()
        total_start = time.perf_counter()
        input_start = total_start

        with profiler.section("sample_prepare"):
            sample, tokens, anchor_index, command_name = _build_sample_from_pwm_info(
                nusc,
                info,
                history_frames=int(args.history_frames),
                no_command=bool(args.no_command),
            )
        raw_state_values.append(sample["observation.state"])

        gt_full = np.asarray(info["gt_planning"], dtype=np.float32)[0]
        gt_eval = gt_full[:eval_future_steps]
        mask = np.asarray(info["gt_planning_mask"], dtype=np.float32)[0, :eval_future_steps]
        valid_counts += mask

        if args.dry_run_gt:
            pred_action = gt_full[:future_action_tokens].copy()
        else:
            assert pipe is not None and norm_tensors is not None and t5_embedding is not None and wam_utils is not None
            with profiler.section("build_ref_video"):
                ref_video = base.build_ref_video_from_sample(
                    sample,
                    history_frames=args.history_frames,
                    per_view_width=args.per_view_width,
                    per_view_height=args.per_view_height,
                    resize_first_width=args.resize_first_width,
                    resize_first_height=args.resize_first_height,
                    view_keys=base.VIEW_KEYS,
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
            generator = torch.Generator(device=device).manual_seed(int(args.seed) + int(pwm_id))
            with profiler.section("model_forward_total"):
                with torch.inference_mode():
                    _, pred_action_norm = pipe(
                        image=ref_video_device,
                        action_chunk=args.action_chunk,
                        state=norm_state,
                        height=args.per_view_height,
                        width=args.per_view_width * len(base.VIEW_KEYS),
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

        pred_eval = pred_action[:eval_future_steps].astype(np.float32, copy=False)
        logs.append(
            {
                "plan": pred_eval[:, :2],
                "gt": gt_eval[:, :2],
                "mask": torch.from_numpy(mask[:, :2].astype(np.float32, copy=False)),
                "id": torch.tensor(int(pwm_id)),
            }
        )
        step_l2 = np.linalg.norm(pred_eval[:, :2] - gt_eval[:, :2], axis=1)
        prediction_rows.append(
            {
                "sample_id": int(sample_id),
                "pwm_id": int(pwm_id),
                "token": str(info["token"]),
                "scene_name": str(info["scene_name"]),
                "frame_idx": int(info.get("frame_idx", -1)),
                "command_pwm": int(info["gt_planning_command"]),
                "command_name": command_name,
                "mask": mask.astype(float).tolist(),
                "pred": pred_eval.tolist(),
                "gt": gt_eval.tolist(),
                "l2": step_l2.astype(float).tolist(),
            }
        )

        if sample_id < int(args.save_debug_samples):
            for rel_idx, (token, state_row) in enumerate(
                zip(base._history_tokens(tokens, anchor_index, int(args.history_frames)), sample["observation.state"])
            ):
                debug_rows.append(
                    {
                        "sample_id": int(sample_id),
                        "pwm_id": int(pwm_id),
                        "scene_name": str(info["scene_name"]),
                        "sample_token": str(info["token"]),
                        "history_rel_index": int(rel_idx - int(args.history_frames) + 1),
                        "history_token": token,
                        "command": command_name,
                        **{base.STATE_NAMES[i]: float(state_row[i]) for i in range(min(len(base.STATE_NAMES), len(state_row)))},
                    }
                )
        if sample_id < int(args.visualize_samples):
            title = (
                f"id={pwm_id} {info['scene_name']} frame={info.get('frame_idx')} "
                f"cmd={command_name} l2@3s={step_l2[min(5, len(step_l2)-1)]:.2f}m"
            )
            _save_visualization(
                vis_dir / f"sample_{sample_id:02d}_pwm_{pwm_id}.png",
                sample,
                pred_eval,
                gt_eval,
                mask[:, 0] > 0,
                title=title,
            )

        profiler.sync_cuda()
        sample_record["end_to_end_total"] = (time.perf_counter() - total_start) * 1000.0
        if args.dry_run_gt:
            sample_record["input_prepare_total"] = (time.perf_counter() - input_start) * 1000.0
        profiler.add_sample_record(sample_record)
        profiler._active_record = None
        if (sample_id + 1) % 25 == 0 or sample_id + 1 == len(eval_records):
            print(f"[{sample_id + 1}/{len(eval_records)}] pwm_id={pwm_id} token={info['token']}")

    _install_nuscenes_quaternion_stub()
    sys.path.insert(0, str(Path(args.pwm_root).resolve()))
    trj_eval = importlib.import_module("nuscenes_kit.Trj_eval")
    evaluator = trj_eval.Planning_Evaluator_mask(args.dataroot, args.pwm_anno_path, future_seconds=3)
    metrics, analysis = evaluator.eval(np.zeros(6, dtype=np.float64), 0, [0.0, 0.0, 0.0], logs)
    metrics["samples_evaluated"] = len(logs)
    metrics["valid_counts"] = valid_counts.tolist()
    metrics["collision_percent"] = {k: float(v) * 100.0 for k, v in metrics.items() if k.startswith("coll_")}
    metrics["config"] = {
        "dataroot": str(args.dataroot),
        "version": str(args.version),
        "pwm_anno_path": str(args.pwm_anno_path),
        "pwm_root": str(args.pwm_root),
        "pwm_frame_idx_min": int(args.pwm_frame_idx_min),
        "history_frames": int(args.history_frames),
        "future_action_tokens": int(future_action_tokens),
        "eval_future_steps": int(eval_future_steps),
        "dry_run_gt": bool(args.dry_run_gt),
        "transformer_path": str(args.transformer_path),
        "norm_mode": str(args.norm_mode),
        "state_norm_mode": str(args.state_norm_mode),
        "return_images": bool(args.return_images),
        "use_geometry_latent": bool(use_geometry_latent),
        "use_action_prefix_cache": bool(args.use_action_prefix_cache),
        "command_source": "PWM gt_planning_command mapped to NAVSIM 4-slot command",
        "no_command": bool(getattr(args, "no_command", False)),
        "pwm_filter_json_path": str(getattr(args, "pwm_filter_json_path", None)),
        "num_eval_samples": int(len(logs)),
    }

    with open(output_dir / "pwm_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(output_dir / "pwm_analysis.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in analysis.items()}, f, indent=2)
    _write_jsonl(output_dir / "wam_pwm_predictions.jsonl", prediction_rows)
    if debug_rows:
        with open(output_dir / "ego_status_debug.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(debug_rows[0].keys()))
            writer.writeheader()
            writer.writerows(debug_rows)
    base._write_latency_outputs(profiler, output_dir, warmup=int(args.profile_warmup), metadata=metrics["config"])

    print(json.dumps(metrics, indent=2))
    print(f"Output dir: {output_dir}")
    return output_dir


def main() -> None:
    run_eval(build_parser().parse_args())


if __name__ == "__main__":
    main()

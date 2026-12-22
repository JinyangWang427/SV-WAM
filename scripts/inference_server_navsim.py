import argparse
import os
import time
import types

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F


NAVSIM_VIEW_KEYS = (
    "observation.images.cam_left_front",
    "observation.images.cam_front",
    "observation.images.cam_right_front",
    "observation.images.cam_right_rear",
    "observation.images.cam_rear",
    "observation.images.cam_left_rear",
)


def _parse_bool_list(value: str) -> list[bool]:
    out = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if part in ("1", "true", "True"):
            out.append(True)
            continue
        if part in ("0", "false", "False"):
            out.append(False)
            continue
        raise ValueError(f"invalid mask element: {part!r} (expected 0/1/true/false)")
    return out


def _parse_str_list(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _pad_last_dim(tensor: torch.Tensor, target_dim: int) -> torch.Tensor:
    if tensor.shape[-1] > target_dim:
        return tensor[..., :target_dim]
    if tensor.shape[-1] < target_dim:
        return torch.nn.functional.pad(tensor, (0, target_dim - int(tensor.shape[-1])), value=0.0)
    return tensor


def _resolve_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name == "bf16":
        return torch.bfloat16
    if dtype_name == "fp16":
        return torch.float16
    if dtype_name == "fp32":
        return torch.float32
    raise ValueError(f"unknown dtype: {dtype_name}")


def _to_tchw_uint8(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 3:
        if x.shape[0] in (1, 3):
            x = x.unsqueeze(0)
        elif x.shape[-1] in (1, 3):
            x = x.permute(2, 0, 1).unsqueeze(0)
        else:
            raise ValueError(f"unexpected image shape: {tuple(x.shape)}")
    elif x.ndim == 4:
        if x.shape[-1] in (1, 3):
            x = x.permute(0, 3, 1, 2).contiguous()
        elif x.shape[1] not in (1, 3):
            raise ValueError(f"unexpected video shape: {tuple(x.shape)}")
    else:
        raise ValueError(f"image tensor must be 3D or 4D, got {tuple(x.shape)}")
    if x.dtype != torch.uint8:
        x_f = x.float()
        if float(x_f.max().item()) <= 1.0:
            x_f = x_f * 255.0
        x = x_f.clamp(0.0, 255.0).to(torch.uint8)
    return x


def _resize_crop_tchw(
    frames_tchw: torch.Tensor,
    dst_width: int,
    dst_height: int,
    resize_first_width: int | None,
    resize_first_height: int | None,
) -> torch.Tensor:
    frames = frames_tchw.float() / 255.0
    if resize_first_width is not None and resize_first_height is not None:
        new_width = int(resize_first_width)
        new_height = int(resize_first_height)
    else:
        height = int(frames.shape[2])
        width = int(frames.shape[3])
        if float(dst_height) / height < float(dst_width) / width:
            new_height = int(round(float(dst_width) / width * height))
            new_width = dst_width
        else:
            new_height = dst_height
            new_width = int(round(float(dst_height) / height * width))
    frames = F.resize(frames, (new_height, new_width), InterpolationMode.BILINEAR)
    x1 = (int(new_width) - int(dst_width)) // 2
    y1 = (int(new_height) - int(dst_height)) // 2
    frames = F.crop(frames, y1, x1, int(dst_height), int(dst_width))
    return frames


def _find_latest_checkpoint(models_dir: str) -> str:
    candidates = []
    for name in os.listdir(models_dir):
        child = os.path.join(models_dir, name)
        if not os.path.isdir(child) or not name.startswith("checkpoint_epoch_") or "_step_" not in name:
            continue
        try:
            step = int(name.rsplit("_step_", 1)[-1])
        except ValueError:
            continue
        candidates.append((step, child))
    if not candidates:
        raise FileNotFoundError(f"No checkpoint directories found under {models_dir}")
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def _resolve_transformer_path(
    model_id: str,
    transformer_path: str | None,
    models_dir: str | None,
    transformer_subdir: str,
) -> str:
    if transformer_path is not None:
        return transformer_path
    if models_dir is not None:
        return os.path.join(_find_latest_checkpoint(models_dir), transformer_subdir)
    candidate = os.path.join(model_id, "transformer")
    if os.path.exists(candidate):
        return candidate
    raise ValueError("Provide --transformer_path or --models_dir, or make sure <model_id>/transformer exists.")


def _save_video(video_tensor: torch.Tensor, save_path: str, fps: int) -> None:
    import torchvision

    vid = video_tensor.detach()
    if vid.ndim == 4 and vid.shape[0] in (1, 3):
        vid = vid.permute(1, 2, 3, 0)
    elif vid.ndim == 3 and vid.shape[0] in (1, 3):
        vid = vid.permute(1, 2, 0).unsqueeze(0)
    if vid.dtype.is_floating_point:
        vid = ((vid + 1.0) / 2.0 * 255.0).clamp(0, 255).to(torch.uint8)
    else:
        vid = vid.to(torch.uint8)
    torchvision.io.write_video(save_path, vid.cpu(), fps=int(fps))


def get_policy(args: argparse.Namespace):
    from diffusers.models import AutoencoderKLWan
    from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
    from svwam.models.transformer_wa_casual import CasualWorldActionTransformer
    from svwam.pipeline.utils import (
        accumulate_relative_pose_sequence,
        add_state_to_action,
        denormalize_action,
        extract_normalization_tensors,
        load_stats,
        load_t5_embedding_from_pkl,
        normalize_state,
    )
    from svwam.pipeline.wa_pipeline import WAPipeline

    device = torch.device(args.device)
    dtype = _resolve_dtype(args.dtype)
    transformer_path = _resolve_transformer_path(
        args.model_id,
        args.transformer_path,
        args.models_dir,
        args.transformer_subdir,
    )
    view_keys = _parse_str_list(args.view_keys)
    per_view_width = int(args.per_view_width)
    per_view_height = int(args.per_view_height)
    dst_width = per_view_width * len(view_keys)
    dst_height = per_view_height

    if per_view_width % 16 != 0 or per_view_height % 16 != 0:
        raise ValueError(
            f"per-view size must be divisible by 16 for Wan VAE/Pipeline, got {(per_view_width, per_view_height)}"
        )
    t5_embedding = load_t5_embedding_from_pkl(args.t5_embedding_pkl, target_len=int(args.t5_len)).to(
        device=device, dtype=torch.float32
    )
    stats = load_stats(args.stats_path)
    norm = extract_normalization_tensors(stats, device=device, state_dim=args.state_dim, action_dim=args.action_dim)
    delta_mask = torch.tensor(_parse_bool_list(args.delta_mask), device=device, dtype=torch.bool)
    if delta_mask.numel() != args.action_dim:
        raise ValueError(
            f"--delta_mask length ({delta_mask.numel()}) must match --action_dim ({args.action_dim})"
        )
    if args.norm_mode in {"diffusiondrive_ego", "epona_relative"} and bool(delta_mask.any()):
        raise ValueError(f"--norm_mode {args.norm_mode} expects direct action poses, so --delta_mask must be all false")

    vae = AutoencoderKLWan.from_pretrained(args.model_id, subfolder="vae", torch_dtype=torch.bfloat16)
    transformer = CasualWorldActionTransformer.from_pretrained(transformer_path).to(dtype)
    # Conditioning is supplied by the precomputed T5 embedding below. Build
    # exactly the same pipeline/scheduler as the published planning evaluator
    # without loading an unused tokenizer, text encoder, or base transformer.
    pipe = WAPipeline(
        tokenizer=None,
        text_encoder=None,
        vae=vae,
        transformer=transformer,
        scheduler=FlowMatchEulerDiscreteScheduler(shift=5.0),
        image_processor=None,
        image_encoder=None,
        transformer_2=None,
        expand_timesteps=bool(args.expand_timesteps),
        prepend_first_history_frame_for_vae=1,
        drop_initial_latent_frames=1,
    )
    pipe.to(device)

    @torch.no_grad()
    def inference(self, observation):
        state = observation["observation.state"]
        if not isinstance(state, torch.Tensor):
            state = torch.as_tensor(state)
        if state.ndim == 1:
            state = state.unsqueeze(0)
        state = _pad_last_dim(state, args.state_dim)
        state = state.to(device=device, dtype=torch.float32)

        images = {}
        for key in view_keys:
            if key not in observation:
                raise KeyError(f"missing observation image key: {key}")
            value = observation[key]
            images[key] = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)

        view_videos = []
        for key in view_keys:
            tchw = _to_tchw_uint8(images[key])
            tchw = _resize_crop_tchw(
                tchw,
                dst_width=per_view_width,
                dst_height=per_view_height,
                resize_first_width=args.resize_first_width,
                resize_first_height=args.resize_first_height,
            )
            view_videos.append(tchw)
        history_len = int(args.history_frames)
        view_videos = [v[-history_len:] if v.shape[0] >= history_len else v for v in view_videos]
        min_t = min(int(v.shape[0]) for v in view_videos)
        view_videos = [v[-min_t:] for v in view_videos]
        ref_video_tchw = torch.cat(view_videos, dim=-1)
        ref_video = ref_video_tchw.permute(1, 0, 2, 3).unsqueeze(0).contiguous()
        ref_video = ref_video * 2.0 - 1.0

        norm_state = normalize_state(state, norm, mode=args.state_norm_mode).to(device=device, dtype=dtype)

        imgs, action = pipe(
            height=dst_height,
            width=dst_width,
            action_chunk=args.action_chunk,
            state=norm_state,
            num_frames=args.num_frames,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.num_inference_steps,
            image=ref_video.to(device=device, dtype=torch.float32),
            action_only=not args.return_images,
            return_dict=False,
            prompt_embeds=t5_embedding.unsqueeze(0).to(device=device, dtype=torch.float32),
            history_action_tokens=0,
            clean_prefix_frames=args.history_frames,
        )

        action = denormalize_action(action[0].float(), norm, mode=args.norm_mode)
        action = action[: args.future_action_tokens]
        state_now = state[-1].float() if state.ndim == 2 else state[0].float()
        action = add_state_to_action(action, state_now, action_chunk=args.future_action_tokens, mask=delta_mask)
        if args.norm_mode == "epona_relative":
            action = accumulate_relative_pose_sequence(action)

        if args.return_images and args.vis_dir:
            try:
                os.makedirs(args.vis_dir, exist_ok=True)
                if not hasattr(self, "_vis_idx"):
                    self._vis_idx = 0
                vis_idx = int(self._vis_idx)
                self._vis_idx = vis_idx + 1
                out_path = os.path.join(args.vis_dir, f"pred_{vis_idx:06d}_{int(time.time())}.mp4")
                _save_video(imgs[0], out_path, fps=int(args.vis_fps))
                print(out_path)
            except Exception as e:
                print(f"visualize failed: {e}")

        return action.cpu()

    pipe.inference = types.MethodType(inference, pipe)
    return pipe


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8093)
    parser.add_argument("--model_id", type=str, default=os.environ.get("WAN_MODEL_ID"))
    parser.add_argument("--transformer_path", type=str, default=None)
    parser.add_argument("--models_dir", type=str, default=os.environ.get("SVWAM_MODELS_DIR"))
    parser.add_argument("--transformer_subdir", type=str, default="transformer", choices=["transformer", "transformer_ema"])
    parser.add_argument("--stats_path", type=str, default=os.environ.get("SVWAM_STATS_PATH"))
    parser.add_argument("--t5_embedding_pkl", type=str, default=os.environ.get("SVWAM_T5_EMBEDDING_PATH"))
    parser.add_argument("--t5_len", type=int, default=64)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--per_view_width", type=int, default=448)
    parser.add_argument("--per_view_height", type=int, default=224)
    parser.add_argument("--history_frames", type=int, default=4)
    parser.add_argument("--history_action_tokens", type=int, default=0, help="deprecated; history action tokens are not used")
    parser.add_argument("--future_action_tokens", type=int, default=12)
    parser.add_argument("--action_chunk", type=int, default=12)
    parser.add_argument("--num_frames", type=int, default=12)
    parser.add_argument("--front_view_index", type=int, default=1)
    parser.add_argument("--num_inference_steps", type=int, default=10)
    parser.add_argument("--guidance_scale", type=float, default=0.0)
    parser.add_argument("--norm_mode", type=str, default="epona_relative", choices=["minmax", "zscore", "diffusiondrive_ego", "epona_relative"])
    parser.add_argument("--state_norm_mode", type=str, default="minmax", choices=["none", "minmax", "zscore", "diffusiondrive_ego"])
    parser.add_argument("--crop_mode", type=str, default="center", choices=["center", "random"])
    parser.add_argument("--resize_first_width", type=int, default=455)
    parser.add_argument("--resize_first_height", type=int, default=256)
    parser.add_argument("--return_images", action="store_true")
    parser.add_argument("--vis_dir", type=str, default="./vis")
    parser.add_argument("--vis_fps", type=int, default=2)
    parser.add_argument("--state_dim", type=int, default=8)
    parser.add_argument("--action_dim", type=int, default=3)
    parser.add_argument("--history_action_key", type=str, default="history_action")
    parser.add_argument("--view_keys", type=str, default=",".join(NAVSIM_VIEW_KEYS))
    parser.add_argument("--delta_mask", type=str, default="0,0,0")
    parser.set_defaults(expand_timesteps=True)
    parser.add_argument("--expand_timesteps", dest="expand_timesteps", action="store_true")
    parser.add_argument("--no_expand_timesteps", dest="expand_timesteps", action="store_false")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    from svwam_nn.sockets import RobotInferenceServer

    policy = get_policy(args)
    server = RobotInferenceServer(policy, host=args.host, port=args.port)
    server.run()


if __name__ == "__main__":
    main()

import copy
import json
import os
 
import numpy as np
import torch
import torch.nn.functional as torch_F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F
 
from svwam_engine import TRANSFORMS

from .wa_transforms import WATransforms
from ..pipeline.utils import extract_normalization_tensors, normalize_action, normalize_state, pad_t5_embedding
 
 
@TRANSFORMS.register
class WATransformsLerobot(WATransforms):
    def __init__(
        self,
        is_train=False,
        dst_size=None,
        num_frames=1,
        fps=16,
        norm_path=None,
        robotype_to_embed_id=None,
        robotype_default_embed_id=0,
        model_action_dim=None,
        model_state_dim=None,
        norm_mode="zscore",
        state_norm_mode=None,
        action_delta_mask=None,
        action_frame_offsets=None,
        image_cfg=None,
        num_views=1,
        view_keys=None,
        state_key="observation.state",
        action_key="action",
        task_key="task",
        t5_len=64,
        default_t5_embedding_path=None,
        resize_first_size=None,
    ):
        if norm_path is None:
            raise ValueError("norm_path is None")
        if isinstance(norm_path, (str, os.PathLike)):
            norm_paths = [str(norm_path)]
        else:
            norm_paths = [str(p) for p in norm_path]
            if len(norm_paths) == 0:
                raise ValueError("norm_path list is empty")
 
        super().__init__(
            is_train=is_train,
            dst_size=dst_size,
            num_frames=num_frames,
            fps=fps,
            norm_path=norm_paths[0],
            image_cfg=image_cfg,
            num_views=num_views,
        )
 
        self.robotype_default_embed_id = int(robotype_default_embed_id)
        self.robotype_to_embed_id = dict(robotype_to_embed_id)
        self.model_action_dim = None if model_action_dim is None else int(model_action_dim)
        if model_state_dim is None:
            model_state_dim = model_action_dim
        self.model_state_dim = None if model_state_dim is None else int(model_state_dim)
        self.norm_mode = str(norm_mode)
        self.state_norm_mode = str(state_norm_mode or norm_mode)
        self.action_delta_mask = None if action_delta_mask is None else np.asarray(action_delta_mask, dtype=bool)
        self.action_frame_offsets = None if action_frame_offsets is None else [int(i) for i in action_frame_offsets]
        if self.action_frame_offsets is not None and len(self.action_frame_offsets) != int(self.num_frames):
            raise ValueError(
                f"len(action_frame_offsets) ({len(self.action_frame_offsets)}) must match num_frames ({self.num_frames})"
            )
 
        self.norm_paths = norm_paths
        self.stats_dicts = []
        for json_path in self.norm_paths:
            with open(json_path, "r", encoding="utf-8") as f:
                self.stats_dicts.append(json.load(f))
            print("Loading stats dict from:", json_path)
 
        if view_keys is None:
            view_keys = [
                "observation.images.cam_high",
                "observation.images.cam_left_wrist",
                "observation.images.cam_right_wrist",
            ]
        self.view_keys = list(view_keys)
        self.front_view_key = "observation.images.cam_front"
        self.state_key = state_key
        self.action_key = action_key
        self.task_key = task_key
        self.t5_len = int(t5_len)
        self.resize_first_size = None if resize_first_size is None else tuple(int(v) for v in resize_first_size)
        self.default_t5_embedding = None
        if default_t5_embedding_path is not None:
            obj = torch.load(default_t5_embedding_path, map_location="cpu")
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
            self.default_t5_embedding = obj.detach().cpu().to(dtype=torch.float32)
        self._warned_unknown_robotype = False
 
    def _parse_robotype(self, robotype):
        if robotype is None:
            return None
        if isinstance(robotype, bytes):
            robotype = robotype.decode("utf-8", errors="ignore")
        if hasattr(robotype, "item"):
            try:
                robotype = robotype.item()
            except Exception as e:
                print(f"Error parsing robotype={robotype!r}: {e}")
        if isinstance(robotype, str):
            robotype = robotype.strip()
        return robotype
 
    def _get_robotype_embed_id(self, data_dict) -> int:
        robotype = self._parse_robotype(data_dict.get("robotype", None))
        if robotype in self.robotype_to_embed_id:
            return int(self.robotype_to_embed_id[robotype])
        if isinstance(robotype, str):
            robotype_l = robotype.lower()
            if "agibot" in robotype_l and "agibot" in self.robotype_to_embed_id:
                return int(self.robotype_to_embed_id["agibot"])
            if "aloha" in robotype_l and "aloha" in self.robotype_to_embed_id:
                return int(self.robotype_to_embed_id["aloha"])
            if "agilex" in robotype_l and "agilex" in self.robotype_to_embed_id:
                return int(self.robotype_to_embed_id["agilex"])
        if not self._warned_unknown_robotype:
            print(f"Unknown robotype={robotype!r}, fallback to {self.robotype_default_embed_id}")
            self._warned_unknown_robotype = True
        return self.robotype_default_embed_id
 
    def _get_stats_dict(self, embed_id: int):
        if not self.stats_dicts:
            return self.stats_dict
        if 0 <= embed_id < len(self.stats_dicts):
            return self.stats_dicts[embed_id]
        if not self._warned_unknown_robotype:
            print(f"robotype_embed_id={embed_id} out of range for norm_paths (len={len(self.stats_dicts)}), fallback to 0")
            self._warned_unknown_robotype = True
        return self.stats_dicts[0]
 
    def _to_nchw_uint8(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            if x.shape[0] in (1, 3):
                x = x[None, ...]
            elif x.shape[-1] in (1, 3):
                x = x.permute(2, 0, 1)[None, ...]
            else:
                x = x[None, ...]
        if x.dim() != 4:
            raise ValueError(f"Unexpected image tensor shape: {tuple(x.shape)}")
        if x.shape[1] not in (1, 3) and x.shape[-1] in (1, 3):
            x = x.permute(0, 3, 1, 2).contiguous()
        if x.dtype != torch.uint8:
            x_f = x.to(dtype=torch.float32)
            x_max = float(x_f.max().item()) if x_f.numel() > 0 else 0.0
            if x_max <= 1.0:
                x_f = x_f * 255.0
            x = x_f.clamp(0.0, 255.0).to(dtype=torch.uint8)
        return x
 
    def _sample_frames(self, frames: torch.Tensor, num: int) -> torch.Tensor:
        t = int(frames.shape[0])
        if t <= 0:
            raise ValueError("Empty video frames")
        if t == 1:
            return frames.repeat(num, 1, 1, 1)
        idx = np.linspace(0, t - 1, num=num, dtype=int)
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=frames.device)
        return torch.index_select(frames, 0, idx_t)
 
    def _process_images(
        self,
        input_images: torch.Tensor,
        dst_width: int,
        dst_height: int,
        return_meta: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, int]]:
        input_images = input_images.to(dtype=torch.float32) / 255.0
        height = int(input_images.shape[2])
        width = int(input_images.shape[3])
        if self.resize_first_size is not None:
            new_width, new_height = int(self.resize_first_size[0]), int(self.resize_first_size[1])
            input_images = F.resize(input_images, (new_height, new_width), InterpolationMode.BILINEAR)
        else:
            if float(dst_height) / height < float(dst_width) / width:
                new_height = int(round(float(dst_width) / width * height))
                new_width = dst_width
            else:
                new_height = dst_height
                new_width = int(round(float(dst_height) / height * width))
            input_images = F.resize(input_images, (new_height, new_width), InterpolationMode.BILINEAR)
        x1 = (new_width - dst_width) // 2
        y1 = (new_height - dst_height) // 2
        input_images = F.crop(input_images, y1, x1, dst_height, dst_width)
        input_images = self.normalize(input_images)
        if not return_meta:
            return input_images
        meta = {
            "orig_height": int(height),
            "orig_width": int(width),
            "resized_height": int(new_height),
            "resized_width": int(new_width),
            "crop_y": int(y1),
            "crop_x": int(x1),
            "dst_height": int(dst_height),
            "dst_width": int(dst_width),
        }
        return input_images, meta

    def _pad_last_dim(self, tensor: torch.Tensor, target_dim: int) -> torch.Tensor:
        if tensor.shape[-1] > target_dim:
            return tensor[..., :target_dim]
        if tensor.shape[-1] < target_dim:
            return torch_F.pad(tensor, (0, target_dim - int(tensor.shape[-1])), value=0.0)
        return tensor

    def _select_action_frames(self, action: torch.Tensor) -> torch.Tensor:
        if self.action_frame_offsets is None:
            return action
        target_len = len(self.action_frame_offsets)
        if action.dim() != 2:
            raise ValueError(f"action tensor must be 2D [T, D], got {tuple(action.shape)}")
        selected = torch.zeros((target_len, action.shape[-1]), dtype=action.dtype, device=action.device)
        valid_positions = []
        valid_source_indices = []
        for pos, src_idx in enumerate(self.action_frame_offsets):
            if src_idx < 0:
                raise ValueError(f"action_frame_offsets must be non-negative, got {src_idx}")
            if src_idx < action.shape[0]:
                valid_positions.append(pos)
                valid_source_indices.append(src_idx)
        if valid_positions:
            pos_t = torch.as_tensor(valid_positions, dtype=torch.long, device=action.device)
            src_t = torch.as_tensor(valid_source_indices, dtype=torch.long, device=action.device)
            selected[pos_t] = action[src_t]
        return selected
 
    def __call__(self, data_dict):
        if self.dst_size is None:
            raise ValueError("dst_size is required")
        dst_width, dst_height = self.dst_size
 
        if "robotype" not in data_dict:
            raise KeyError("Missing robotype key")
        robotype_embed_id = self._get_robotype_embed_id(data_dict)
        stats_dict = self._get_stats_dict(robotype_embed_id)
 
        views = []
        front_view_image = None
        front_view_meta = None
        raw_front_camera_meta = data_dict.get("visualization.front_camera_meta", None)
        for k in self.view_keys[: self.num_views]:
            if k not in data_dict:
                raise KeyError(f"Missing view key: {k}")
            v = data_dict[k]
            if isinstance(v, np.ndarray):
                v = torch.from_numpy(v)
            if not isinstance(v, torch.Tensor):
                raise TypeError(f"Unsupported image type for {k}: {type(v)}")
            v = self._to_nchw_uint8(v)
            if k == self.front_view_key and raw_front_camera_meta is not None:
                v, crop_meta = self._process_images(v, dst_width=dst_width, dst_height=dst_height, return_meta=True)
                front_view_image = v[0].clone()
                front_view_meta = {
                    "cam_intrinsic": torch.as_tensor(raw_front_camera_meta["cam_intrinsic"], dtype=torch.float32),
                    "distortion": torch.as_tensor(raw_front_camera_meta["distortion"], dtype=torch.float32),
                    "sensor2lidar_rotation": torch.as_tensor(raw_front_camera_meta["sensor2lidar_rotation"], dtype=torch.float32),
                    "sensor2lidar_translation": torch.as_tensor(raw_front_camera_meta["sensor2lidar_translation"], dtype=torch.float32),
                    "lidar2ego_rotation": torch.as_tensor(raw_front_camera_meta["lidar2ego_rotation"], dtype=torch.float32),
                    "lidar2ego_translation": torch.as_tensor(raw_front_camera_meta["lidar2ego_translation"], dtype=torch.float32),
                    "orig_height": torch.tensor(crop_meta["orig_height"], dtype=torch.float32),
                    "orig_width": torch.tensor(crop_meta["orig_width"], dtype=torch.float32),
                    "resized_height": torch.tensor(crop_meta["resized_height"], dtype=torch.float32),
                    "resized_width": torch.tensor(crop_meta["resized_width"], dtype=torch.float32),
                    "crop_y": torch.tensor(crop_meta["crop_y"], dtype=torch.float32),
                    "crop_x": torch.tensor(crop_meta["crop_x"], dtype=torch.float32),
                    "dst_height": torch.tensor(crop_meta["dst_height"], dtype=torch.float32),
                    "dst_width": torch.tensor(crop_meta["dst_width"], dtype=torch.float32),
                }
            else:
                v = self._process_images(v, dst_width=dst_width, dst_height=dst_height)
            views.append(v)
 
        if len(views) == 1:
            input_images = views[0]
        else:
            input_images = torch.cat(views, dim=-1)
 
        data_dict["input_images"] = input_images
 
        if self.image_cfg is not None:
            ref_masks, ref_latent_masks = self.mask_generator.get_mask(data_dict["input_images"].shape[0])
            ref_masks = ref_masks[:, None, None, None]
            ref_latent_masks = ref_latent_masks[None, :, None, None]
            ref_images = data_dict["input_images"].clone() * ref_masks
            data_dict["input_ref_images"] = ref_images
            data_dict["input_ref_masks"] = ref_latent_masks
 
        action = data_dict[self.action_key]
        if isinstance(action, np.ndarray):
            action = torch.from_numpy(action)
        state = data_dict[self.state_key]
        if isinstance(state, np.ndarray):
            state = torch.from_numpy(state)
 
        action = action.to(dtype=torch.float32)
        state = state.to(dtype=torch.float32)

        if action.dim() == 1:
            action = action[None, :]
        if state.dim() == 1:
            state = state[None, :]
        action = self._select_action_frames(action)
 
        if action.shape[0] != self.num_frames:
            t = int(self.num_frames)
            cur_t = int(action.shape[0])
            if cur_t >= t:
                action = action[:t]
            else:
                pad = torch.zeros((t - cur_t, action.shape[1]), dtype=action.dtype, device=action.device)
                action = torch.cat([action, pad], dim=0)
        raw_action = action.clone()
        raw_state = state.clone()

        assert self.model_action_dim is not None, "model_action_dim must be provided"
        assert self.model_state_dim is not None, "model_state_dim must be provided"
        action_d = int(self.model_action_dim)
        state_d = int(self.model_state_dim)
        state = self._pad_last_dim(state, state_d)
        action = self._pad_last_dim(action, action_d)
 
        effective_base = None
        if self.action_delta_mask is not None:
            base = self.action_delta_mask.copy()
            effective_base = base.copy()
        else:
            delta_mask_templates = {
                0: np.array([True, True, True, True, True, True, False, True, True, True, True, True, True, False], dtype=bool),
                1: np.array([True, True, True, True, True, True, True, False, True, True, True, True, True, True, True, False], dtype=bool),
            }
            base = delta_mask_templates.get(robotype_embed_id, None)
            assert base is not None, f"robotype_embed_id {robotype_embed_id} not found in delta_mask_templates"
            effective_base = base.copy()
        if action_d > len(base):
            base = np.pad(base, (0, action_d - len(base)), constant_values=False)
        else:
            base = base[:action_d]
 
        mask_t = torch.as_tensor(base, dtype=torch.bool, device=action.device)
        idx = torch.nonzero(mask_t, as_tuple=False).flatten()
        delta = action.clone()
        valid_idx = idx[idx < state.shape[-1]]
        if valid_idx.numel() > 0:
            delta[:, valid_idx] = action[:, valid_idx] - state[:, valid_idx]

        if self.norm_mode in {"diffusiondrive_ego", "epona_relative"} and bool(mask_t.any()):
            raise ValueError(f"{self.norm_mode} normalization expects direct action poses, but action_delta_mask contains delta dimensions")

        norm_tensors = extract_normalization_tensors(
            stats_dict,
            device=action.device,
            state_dim=state_d,
            action_dim=action_d,
        )
        norm_state = normalize_state(state, norm_tensors, mode=self.state_norm_mode)
        action_to_normalize = action if self.norm_mode == "diffusiondrive_ego" else delta
        norm_action = normalize_action(action_to_normalize, norm_tensors, mode=self.norm_mode)
 
        prompt = data_dict.get("t5_embedding", None)
        if prompt is None:
            prompt = self.default_t5_embedding
        assert prompt is not None, "t5_embedding must be provided"
        if isinstance(prompt, np.ndarray):
            prompt = torch.from_numpy(prompt)
        prompt = prompt.to(dtype=torch.float32)
        prompt_embeds = pad_t5_embedding(prompt, target_len=int(self.t5_len))
 
        out = {}
        out["fps"] = torch.tensor(self.fps, dtype=torch.float32)
        out["images"] = data_dict["input_images"]
        out["ref_images"] = data_dict.get("input_ref_images", None)
        out["ref_masks"] = data_dict.get("input_ref_masks", None)
        out["prompt_embeds"] = prompt_embeds
        out["action"] = norm_action
        out["state"] = norm_state
        out["action_raw"] = raw_action
        out["state_raw"] = raw_state
        out["robotype_embed_id"] = torch.tensor(int(robotype_embed_id), dtype=torch.long)
        if front_view_image is not None and front_view_meta is not None:
            out["visualization.front_image"] = front_view_image
            out["visualization.front_camera_meta"] = front_view_meta
 
        keys = list(out.keys())
        for k in keys:
            if out[k] is None:
                out.pop(k)
 
        dim = out["action"].shape[-1]
        effective_dim = int(np.asarray(effective_base).shape[0]) if effective_base is not None else dim
        effective_dim = min(effective_dim, dim)
        out["action_dim_mask"] = (torch.arange(dim, device=out["action"].device) < effective_dim).to(dtype=torch.bool)
 
        return out

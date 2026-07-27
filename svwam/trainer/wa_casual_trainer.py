import functools
import io
import os

import torch
import torch.nn.functional as F
from diffusers.models import AutoencoderKLWan
from einops import rearrange
from svwam_engine import Trainer, ModuleDict
import torch.nn as nn
from PIL import Image
import imageio
import numpy as np
import matplotlib.pyplot as plt
from diffusers.video_processor import VideoProcessor
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from tensorboard.compat.proto.summary_pb2 import Summary

from ..models.transformer_wa_casual import CasualWorldActionTransformer, WanRotaryPosEmbed1D
from ..pipeline.utils import (
    accumulate_relative_pose_sequence,
    denormalize_action,
    denormalize_diffusiondrive_ego_pose,
    denormalize_epona_relative_pose,
    extract_normalization_tensors,
    load_stats,
    normalize_action,
    normalize_diffusiondrive_ego_pose,
    normalize_epona_relative_pose,
)


def _downsample_first_frame_mask(first_frame_mask: torch.Tensor, patch_h: int, patch_w: int) -> torch.Tensor:
    token_h = int(first_frame_mask.shape[-2]) // int(patch_h)
    token_w = int(first_frame_mask.shape[-1]) // int(patch_w)
    cropped = first_frame_mask[..., : token_h * patch_h, : token_w * patch_w]
    return cropped[..., ::patch_h, ::patch_w]


def _get_frame_per_tokens(first_frame_mask: torch.Tensor, patch_h: int, patch_w: int) -> int:
    token_h = int(first_frame_mask.shape[-2]) // int(patch_h)
    token_w = int(first_frame_mask.shape[-1]) // int(patch_w)
    return token_h * token_w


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


class CasualWATrainer(Trainer):
    def _get_tensorboard_writer(self):
        if not self.is_main_process:
            return None
        try:
            return self.accelerator.get_tracker("tensorboard", unwrap=True)
        except Exception:
            return None

    def _log_tensorboard_video(self, tag: str, tensor_video: torch.Tensor, fps: int = 16) -> None:
        writer = self._get_tensorboard_writer()
        if writer is None:
            return
        video = tensor_video.detach().float().cpu()
        if video.ndim != 5:
            return
        if video.shape[1] in (1, 3):
            video = video.permute(0, 2, 1, 3, 4).contiguous()
        elif video.shape[2] not in (1, 3):
            return
        video = video.clamp(-1.0, 1.0)
        video = ((video + 1.0) / 2.0).clamp(0.0, 1.0)
        frames = (video[0] * 255.0).round().to(torch.uint8)
        pil_frames = [Image.fromarray(frame.permute(1, 2, 0).numpy()) for frame in frames]
        if not pil_frames:
            return
        duration_ms = max(1, int(round(1000.0 / max(float(fps), 1.0))))
        buffer = io.BytesIO()
        pil_frames[0].save(
            buffer,
            format="GIF",
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=0,
        )
        summary_image = Summary.Image(
            height=pil_frames[0].height,
            width=pil_frames[0].width,
            colorspace=3,
            encoded_image_string=buffer.getvalue(),
        )
        summary = Summary(value=[Summary.Value(tag=tag, image=summary_image)])
        writer._get_file_writer().add_summary(summary, global_step=self.cur_step)

    def _log_tensorboard_figure(self, tag: str, fig) -> None:
        writer = self._get_tensorboard_writer()
        if writer is None:
            return
        writer.add_figure(tag, fig, global_step=self.cur_step, close=False)

    def _log_tensorboard_scalar(self, tag: str, value) -> None:
        writer = self._get_tensorboard_writer()
        if writer is None:
            return
        accelerator = getattr(self, "accelerator", None)
        if accelerator is not None and not bool(getattr(accelerator, "sync_gradients", True)):
            return
        try:
            if isinstance(value, torch.Tensor):
                scalar = value.detach().float().mean()
                if not torch.isfinite(scalar):
                    return
                scalar = float(scalar.cpu().item())
            else:
                scalar = float(value)
        except Exception:
            return
        writer.add_scalar(tag, scalar, global_step=self.cur_step)

    def get_models(self, model_config):
        pretrained = get_model_path(model_config.pretrained)
        self.flow_shift = model_config.flow_shift
        self.expand_timesteps = model_config.get("expand_timesteps", False)
        self.action_repeats = model_config.get("action_repeats", 1)
        self.state_repeats = model_config.get("state_repeats", 1)
        self.action_dim = int(model_config.get("action_dim", 14))
        self.state_dim = int(model_config.get("state_dim", self.action_dim))
        self.view_interval = 50
        self.view_dir = model_config.view_dir
        self.video_fps = int(model_config.get("video_fps", 16))
        self.visual_decode_size = model_config.get("visual_decode_size", None)
        if self.visual_decode_size is not None:
            self.visual_decode_size = tuple(int(v) for v in self.visual_decode_size)
        self.visualize_input_video = bool(model_config.get("visualize_input_video", True))
        self.visualize_pred_video = bool(model_config.get("visualize_pred_video", True))
        self.front_view_index = int(model_config.get("front_view_index", 1))
        self.num_views = int(model_config.get("num_views", 1))
        self.action_norm_mode = model_config.get("action_norm_mode", "diffusiondrive_ego")
        self.action_diffusion_weight = float(model_config.get("action_diffusion_weight", 1.0))
        self.history_action_tokens = int(model_config.get("history_action_tokens", 0))
        self.future_only_action_loss = bool(model_config.get("future_only_action_loss", False))
        self.future_action_loss_max_weight = max(1.0, float(model_config.get("future_action_loss_max_weight", 1.0)))
        self.future_action_loss_power = max(1e-6, float(model_config.get("future_action_loss_power", 1.0)))
        self.soft_dac_loss_weight = max(0.0, float(model_config.get("soft_dac_loss_weight", 0.0)))
        self.soft_dac_safe_margin = float(model_config.get("soft_dac_safe_margin", 0.2))
        self.soft_dac_temperature = max(1e-4, float(model_config.get("soft_dac_temperature", 0.2)))
        self.soft_dac_oob_distance = max(
            self.soft_dac_safe_margin,
            float(model_config.get("soft_dac_oob_distance", 5.0)),
        )
        self.soft_dac_simulator = str(model_config.get("soft_dac_simulator", "none")).lower()
        self.soft_dac_num_sim_poses = int(model_config.get("soft_dac_num_sim_poses", 40))
        self.soft_dac_sim_interval = float(model_config.get("soft_dac_sim_interval", 0.1))
        self.soft_dac_action_interval = float(model_config.get("soft_dac_action_interval", 0.5))
        self.soft_dac_tracking_horizon = int(model_config.get("soft_dac_tracking_horizon", 10))
        self.soft_dac_aggregation = str(model_config.get("soft_dac_aggregation", "mean")).lower()
        self.soft_dac_agg_temperature = max(1e-4, float(model_config.get("soft_dac_agg_temperature", 0.1)))
        self.sim_alignment_loss_weight = max(0.0, float(model_config.get("sim_alignment_loss_weight", 0.0)))
        self.sim_alignment_smooth_l1_beta = max(
            1e-6,
            float(model_config.get("sim_alignment_smooth_l1_beta", 0.1)),
        )
        self.sim_alignment_downsample_stride = int(model_config.get("sim_alignment_downsample_stride", 0))
        vehicle_params = get_pacifica_parameters()
        self.ego_half_length = float(vehicle_params.half_length)
        self.ego_half_width = float(vehicle_params.half_width)
        self.ego_rear_axle_to_center = float(vehicle_params.rear_axle_to_center)
        self.ego_wheel_base = float(vehicle_params.wheel_base)
        self._warned_missing_soft_dac_field = False
        self.visual_loss_weight = float(model_config.get("visual_loss_weight", 1.0))
        self.use_geometry_latent = False
        self.clean_prefix_frames = int(model_config.get("clean_prefix_frames", 1))
        prefix_visible_future_values = model_config.get("prefix_visible_future_values", [])
        prefix_visible_future_probs = model_config.get("prefix_visible_future_probs", [])
        if len(prefix_visible_future_values) != len(prefix_visible_future_probs):
            raise ValueError("prefix_visible_future_values and prefix_visible_future_probs must have the same length")
        self.prefix_visible_future_values = tuple(max(0, int(v)) for v in prefix_visible_future_values)
        self.prefix_visible_future_probs = tuple(float(v) for v in prefix_visible_future_probs)
        # Single switch for 4-frame reference alignment with Wan VAE temporal 4n+1 behavior.
        # ON: prepend one frame before encode, keep L0 aside for decode, and train on L1...
        # OFF: use original VAE path without prepend/L0 stashing.
        self.use_4frame_reference_vae_alignment = bool(model_config.get("use_4frame_reference_vae_alignment", False))
        self.visualize_front_trajectory = bool(model_config.get("visualize_front_trajectory", False))
        self.norm_tensors = None
        norm_stats_path = model_config.get("norm_stats_path", None)
        if norm_stats_path is not None:
            stats = load_stats(norm_stats_path)
            self.norm_tensors = extract_normalization_tensors(
                stats,
                device=self.device,
                state_dim=self.state_dim,
                action_dim=self.action_dim,
            )
        model = dict()
        # vae
        vae_pretrained = model_config.get('vae_pretrained', os.path.join(pretrained, 'vae'))
        vae_dtype = model_config.get('vae_dtype', self.dtype)
        vae = AutoencoderKLWan.from_pretrained(vae_pretrained)
        vae.requires_grad_(False)
        vae.to(self.device, dtype=vae_dtype)
        self.vae = vae
        self.vae_scale_factor_temporal = self.vae.config.scale_factor_temporal if getattr(self, "vae", None) else 4
        self.vae_scale_factor_spatial = self.vae.config.scale_factor_spatial if getattr(self, "vae", None) else 8
        self.latents_mean = torch.tensor(self.vae.config.latents_mean).view(1, self.vae.config.z_dim, 1, 1, 1).to(
            self.device, dtype=vae_dtype)
        self.latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
            self.device, dtype=vae_dtype)
        self.video_processor = VideoProcessor(vae_scale_factor=self.vae_scale_factor_spatial)
        # transformer
        transformer_pretrained = model_config.get('transformer_pretrained', os.path.join(pretrained, 'transformer'))
        if model_config.get("unpretrain", False):
            print("Load unet from config only.")
            transformer = CasualWorldActionTransformer.from_config(transformer_pretrained, torch_dtype=self.dtype)
        else:
            transformer = CasualWorldActionTransformer.from_pretrained(transformer_pretrained, torch_dtype=self.dtype)

        transformer = configure_transformer_token_modules(
            transformer,
            action_dim=self.action_dim,
            state_dim=self.state_dim,
        )
        transformer_cfg = model_config.get('transformer', dict())
        transformer = process_transformer(transformer, transformer_cfg)
        self.transformer_spatial_patch_size = tuple(int(v) for v in transformer.config.patch_size[1:])
        transformer.to(self.device, dtype=self.dtype)
        model.update(transformer=transformer)
        # model
        checkpoint = model_config.get('checkpoint', None)
        strict = model_config.get('strict', True)
        self.load_checkpoint(checkpoint, list(model.values()), strict=strict)
        model = ModuleDict(model)
        model.train()
        return model

    def forward_step(self, batch_dict):
        transformer = functools.partial(self.model, 'transformer')
        images = batch_dict['images']
        bs = images.shape[0]
        prompt_embeds = batch_dict['prompt_embeds']
        timestep, sigma = self.get_timestep_and_sigma(images.shape[0], images.ndim)
        action = batch_dict['action']
        gt_action_norm = action.float()
        state = batch_dict['state']
        vis_fps = self._get_batch_fps(batch_dict)
        raw_action = batch_dict.get("action_raw", None)
        input_action_vis = raw_action if raw_action is not None else action
        self.vae_decode(action=input_action_vis, sign='input_action')
        do_visualize = self.if_visualize()
        if self.state_repeats > 1:
            state = state.repeat(1, self.state_repeats, 1)
        if self.action_repeats > 1:
            action = action.repeat(1, self.action_repeats, 1)
        # inputs
        visual_latents, visual_prepend_latents = self.forward_vae(images, return_prepend_latents=True)
        geometry_latents = None
        if self.visualize_input_video:
            front_images = self._extract_front_video(images, batch_dict)
            front_latents = self._extract_front_latents(visual_latents, batch_dict)
            front_prepend_latents = (
                self._extract_front_latents(visual_prepend_latents, batch_dict)
                if visual_prepend_latents is not None
                else None
            )
            front_decode_size = self._get_front_decode_size(batch_dict)
            if front_images is not None:
                self.vae_decode(images=front_images, sign='input_front_raw', fps=vis_fps)
            if front_latents is not None:
                self.vae_decode(
                    latents=front_latents,
                    prepend_latents=front_prepend_latents,
                    sign='input_front_visual',
                    fps=vis_fps,
                    decode_size=front_decode_size,
                )
        visual_noise = torch.randn_like(visual_latents)
        visual_target = visual_noise - visual_latents
        noisy_visual_latents = visual_noise * sigma + visual_latents * (1 - sigma)
        noisy_geometry_latents = None
        action_sigma = sigma.squeeze(-1).squeeze(-1)
        action_noise = torch.randn_like(action)
        action_target = action_noise - action
        noisy_action = action_noise * action_sigma + action * (1 - action_sigma)
        history_tokens = min(max(int(self.history_action_tokens), 0), int(action.shape[1]))
        visible_future_prefix_frames = self._sample_visible_future_prefix_frames(
            device=action.device,
            max_available_frames=max(0, int(images.shape[1]) - int(self.clean_prefix_frames)),
            max_action_future_tokens=max(0, int(action.shape[1]) - history_tokens),
        )
        visible_action_tokens = min(int(action.shape[1]), history_tokens + int(visible_future_prefix_frames))
        if visible_action_tokens > 0:
            noisy_action[:, :visible_action_tokens] = action[:, :visible_action_tokens]
            action_target[:, :visible_action_tokens] = 0.0
        # loss
        prompt_embeds = prompt_embeds.to(self.dtype)
        if self.expand_timesteps:
            num_latent_frames = visual_latents.shape[2]
            latent_height = visual_latents.shape[-2]
            latent_width = visual_latents.shape[-1]
            clean_prefix_frames = max(
                1,
                min(int(self.clean_prefix_frames) + int(visible_future_prefix_frames), int(images.shape[1])),
            )
            ref_images = images[:, :clean_prefix_frames]
            ref_visual_latents = self.forward_vae(ref_images)
            first_frame_mask = torch.ones(
                bs, 1, num_latent_frames, latent_height, latent_width, dtype=visual_latents.dtype, device=visual_latents.device
            )
            clean_prefix_latents = max(1, min(num_latent_frames, int((clean_prefix_frames - 1) // self.vae_scale_factor_temporal + 1)))
            first_frame_mask[:, :, :clean_prefix_latents] = 0
            insert_noisy_visual_latents = noisy_visual_latents.clone()
            copy_prefix_latents = min(clean_prefix_latents, int(ref_visual_latents.shape[2]))
            insert_noisy_visual_latents[:, :, :copy_prefix_latents] = ref_visual_latents[:, :, :copy_prefix_latents]
            insert_noisy_geometry_latents = None
            patch_h, patch_w = self.transformer_spatial_patch_size
            latent_token_mask = _downsample_first_frame_mask(first_frame_mask, patch_h, patch_w)
            temp_ts = (latent_token_mask * timestep[:, None, None, None, None]).reshape(bs, -1)
            # batch_size, seq_len
            timestep = temp_ts
        elif 'ref_images' in batch_dict:
            num_latent_frames = visual_latents.shape[2]
            latent_height = visual_latents.shape[-2]
            latent_width = visual_latents.shape[-1]
            ref_images = batch_dict['ref_images']
            ref_visual_latents = self.forward_vae(ref_images)[:, :, :1]
            first_frame_mask = torch.ones(
                bs, 1, num_latent_frames, latent_height, latent_width, dtype=visual_latents.dtype, device=visual_latents.device
            )
            clean_prefix_latents = max(1, min(num_latent_frames, int((self.clean_prefix_frames - 1) // self.vae_scale_factor_temporal + 1)))
            first_frame_mask[:, :, :clean_prefix_latents] = 0
            insert_noisy_visual_latents = (1 - first_frame_mask) * ref_visual_latents + first_frame_mask * noisy_visual_latents
            insert_noisy_geometry_latents = None
        else:
            num_latent_frames = visual_latents.shape[2]
            latent_height = visual_latents.shape[-2]
            latent_width = visual_latents.shape[-1]
            first_frame_mask = torch.ones(
                bs, 1, num_latent_frames, latent_height, latent_width, dtype=visual_latents.dtype, device=visual_latents.device
            )
            first_frame_mask[:, :, :1] = 0
            insert_noisy_visual_latents = (1 - first_frame_mask) * visual_latents + first_frame_mask * noisy_visual_latents
            insert_noisy_geometry_latents = None
        insert_noisy_visual_latents = insert_noisy_visual_latents.to(self.dtype)
        prefix_ref_visual_latents = insert_noisy_visual_latents
        num_state_tokens = state.shape[1]
        num_action_tokens = action.shape[1]
        noise_t = timestep[:, None] if timestep.ndim == 1 else timestep[:, -2:-1]
        noisy_action = noisy_action.to(self.dtype)
        state = state.to(self.dtype)
        clean_prefix_latents = int((first_frame_mask[0, 0, :, 0, 0] == 0).sum().item())
        ref_visual_latents = insert_noisy_visual_latents[:, :, :clean_prefix_latents]
        noisy_visual_latents = insert_noisy_visual_latents[:, :, clean_prefix_latents:]
        ref_latents = ref_visual_latents
        noisy_latents = noisy_visual_latents
        latent_mask = first_frame_mask
        patch_h, patch_w = self.transformer_spatial_patch_size
        frame_per_tokens = _get_frame_per_tokens(latent_mask, patch_h, patch_w)
        latent_token_mask = _downsample_first_frame_mask(latent_mask, patch_h, patch_w)
        num_ref_tokens = clean_prefix_latents * frame_per_tokens
        video_timestep_tokens = (latent_token_mask[:, 0] * noise_t[:, :, None, None]).reshape(bs, -1)
        action_timestep = torch.zeros(bs, num_action_tokens, device=noisy_latents.device, dtype=noisy_latents.dtype)
        if visible_action_tokens < num_action_tokens:
            action_timestep[:, visible_action_tokens:] = noise_t
        timestep = torch.cat(
            [
                torch.zeros(bs, num_state_tokens, device=noisy_latents.device, dtype=noisy_latents.dtype),
                video_timestep_tokens[:, :num_ref_tokens],
                action_timestep,
                video_timestep_tokens[:, num_ref_tokens:],
            ],
            dim=1,
        )
        latent_pred, action_pred = transformer(
            ref_latents=ref_latents,
            noisy_latents=noisy_latents,
            timestep=timestep,
            encoder_hidden_states=prompt_embeds,
            return_dict=False,
            action=noisy_action,
            state=state,
            history_action_tokens=visible_action_tokens,
        )
        visual_pred = latent_pred
        if do_visualize:
            with torch.no_grad():
                if self.expand_timesteps:
                    pred_x0 = insert_noisy_visual_latents - visual_pred * sigma
                    pred_x0 = (1 - first_frame_mask) * prefix_ref_visual_latents + first_frame_mask * pred_x0
                else:
                    pred_x0 = noisy_visual_latents - visual_pred[:, :, clean_prefix_latents:] * sigma
                if self.visualize_pred_video:
                    pred_front_latents = self._extract_front_latents(pred_x0, batch_dict)
                    pred_front_prepend_latents = (
                        self._extract_front_latents(visual_prepend_latents, batch_dict)
                        if visual_prepend_latents is not None
                        else None
                    )
                    if pred_front_latents is not None:
                        self.vae_decode(
                            latents=pred_front_latents,
                            prepend_latents=pred_front_prepend_latents,
                            sign='pred_front_visual',
                            fps=vis_fps,
                            decode_size=self._get_front_decode_size(batch_dict),
                        )
                pred_action = noisy_action - action_pred * action_sigma
                if self.action_repeats > 1:
                    pred_action = pred_action.reshape(bs, self.action_repeats, -1, self.action_dim)
                    pred_action = pred_action.mean(1)
                rebase_index = history_tokens - 1 if history_tokens > 0 else None
                pred_action_vis = self._format_action_for_visualization(pred_action, normalized=True, rebase_index=rebase_index)
                gt_action_vis = (
                    self._format_action_for_visualization(raw_action, normalized=False, rebase_index=rebase_index)
                    if raw_action is not None
                    else self._format_action_for_visualization(action, normalized=True, rebase_index=rebase_index)
                )
                self.vae_decode(action=pred_action_vis, sign='action_visual', target_action=gt_action_vis)
                self._log_front_trajectory_overlay(batch_dict, gt_action_vis, pred_action_vis)
        visual_loss = ((visual_pred.float() - visual_target.float()) * first_frame_mask) ** 2
        visual_loss = self.visual_loss_weight * visual_loss.mean()
        action_diffusion_residual = (action_pred.float() - action_target.float()) ** 2
        if self.action_repeats > 1:
            action_diffusion_residual = self._reduce_action_repeats(action_diffusion_residual)
        history_tokens_for_loss = min(max(int(visible_action_tokens), 0), int(gt_action_norm.shape[1]))
        token_weights = self._build_action_token_weights(
            num_tokens=int(gt_action_norm.shape[1]),
            history_tokens=history_tokens_for_loss,
            device=action_diffusion_residual.device,
            dtype=action_diffusion_residual.dtype,
        )
        action_diffusion_loss = self._weighted_action_loss(action_diffusion_residual, token_weights)
        action_loss = self.action_diffusion_weight * action_diffusion_loss
        pred_action_clean = noisy_action.float() - action_pred.float() * action_sigma.float()
        if self.action_repeats > 1:
            pred_action_clean = self._reduce_action_repeats(pred_action_clean)
        soft_dac_loss = action_loss.new_zeros(())
        sim_alignment_loss = action_loss.new_zeros(())
        if self.soft_dac_loss_weight > 0.0:
            soft_dac_loss = self._compute_soft_dac_loss(
                pred_action_clean,
                history_tokens=history_tokens_for_loss,
                batch_dict=batch_dict,
            )
            action_loss = action_loss + self.soft_dac_loss_weight * soft_dac_loss
        if self.sim_alignment_loss_weight > 0.0:
            sim_alignment_loss = self._compute_sim_alignment_loss(
                pred_action_clean,
                gt_action_norm,
                raw_action,
                history_tokens=history_tokens_for_loss,
                batch_dict=batch_dict,
            )
            action_loss = action_loss + self.sim_alignment_loss_weight * sim_alignment_loss
        self._log_tensorboard_scalar("aux_loss/action_diffusion_raw", action_diffusion_loss)
        self._log_tensorboard_scalar(
            "aux_loss/action_diffusion_weighted",
            self.action_diffusion_weight * action_diffusion_loss,
        )
        self._log_tensorboard_scalar("aux_loss/soft_dac_raw", soft_dac_loss)
        self._log_tensorboard_scalar("aux_loss/soft_dac_weighted", self.soft_dac_loss_weight * soft_dac_loss)
        self._log_tensorboard_scalar("aux_loss/sim_alignment_raw", sim_alignment_loss)
        self._log_tensorboard_scalar(
            "aux_loss/sim_alignment_weighted",
            self.sim_alignment_loss_weight * sim_alignment_loss,
        )
        self._log_tensorboard_scalar("aux_loss/action_total_with_aux", action_loss)

        loss = {
            'visual_loss': visual_loss,
            'action_loss': action_loss,
        }
        return loss

    def _normalize_vae_latents(self, latents):
        return (latents - self.latents_mean) * self.latents_std

    def forward_vae(self, images, return_prepend_latents=False):
        images = images.to(self.vae.dtype)
        did_prepend = False
        if self.use_4frame_reference_vae_alignment and images.ndim == 5 and images.shape[1] > 0:
            # For 4-frame reference, prepend one frame so temporal length matches Wan VAE 4n+1 expectation.
            prefix = images[:, :1]
            images = torch.cat([prefix, images], dim=1)
            did_prepend = True
        with torch.no_grad():
            images = rearrange(images, 'b t c h w -> b c t h w')
            latents = self.vae.encode(images).latent_dist.mode()
        prepend_latents = None
        if self.use_4frame_reference_vae_alignment and did_prepend and latents.shape[2] > 1:
            # L0 is not trained/predicted, but it must be kept so decode can restore the true 4n+1 VAE timeline.
            prepend_latents = latents[:, :, :1]
            latents = latents[:, :, 1:]
        latents = self._normalize_vae_latents(latents)
        if prepend_latents is not None:
            prepend_latents = self._normalize_vae_latents(prepend_latents)
        if return_prepend_latents:
            return latents, prepend_latents
        return latents

    def get_timestep_and_sigma(self, batch_size, ndim):
        sigma = torch.rand(batch_size).to(self.device)
        # flow_shift: 5.0 for 720P, 3.0 for 480P
        sigma = self.flow_shift * sigma / (1 + (self.flow_shift - 1) * sigma)
        timestep = torch.round(sigma * 1000).long()
        sigma = timestep.float() / 1000
        while len(sigma.shape) < ndim:
            sigma = sigma.unsqueeze(-1)
        return timestep, sigma

    def if_visualize(self):
        return self.process_index == 0 and (self.cur_step % self.view_interval == 0 or self.cur_step == 1) and len(self._outputs) == 0

    def _get_batch_fps(self, batch_dict) -> int:
        fps = batch_dict.get("fps", None)
        if fps is None:
            return int(self.video_fps)
        if isinstance(fps, torch.Tensor):
            return max(1, int(round(float(fps.flatten()[0].item()))))
        return max(1, int(round(float(fps))))

    def _denormalize_action_for_visualization(self, action: torch.Tensor) -> torch.Tensor:
        if self.norm_tensors is None:
            return action.detach()
        action = action.detach().to(device=self.device, dtype=torch.float32)
        return denormalize_action(action, self.norm_tensors, mode=self.action_norm_mode)

    def _reduce_action_repeats(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.action_repeats <= 1:
            return tensor
        return tensor.reshape(tensor.shape[0], self.action_repeats, -1, tensor.shape[-1]).mean(1)

    def _build_action_token_weights(self, num_tokens: int, history_tokens: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        weights = torch.ones(num_tokens, device=device, dtype=dtype)
        history_tokens = min(max(int(history_tokens), 0), int(num_tokens))
        if self.future_only_action_loss and history_tokens > 0:
            weights[:history_tokens] = 0.0
        future_tokens = int(num_tokens) - history_tokens
        if future_tokens > 0:
            ramp = torch.linspace(0.0, 1.0, future_tokens, device=device, dtype=dtype)
            ramp = ramp.pow(self.future_action_loss_power)
            weights[history_tokens:] = 1.0 + (self.future_action_loss_max_weight - 1.0) * ramp
        return weights

    def _weighted_action_loss(self, residual: torch.Tensor, token_weights: torch.Tensor) -> torch.Tensor:
        weights = token_weights.view(1, -1, 1).to(device=residual.device, dtype=residual.dtype)
        weighted = residual * weights
        denom = weights.expand_as(residual).sum().clamp_min(1e-8)
        return weighted.sum() / denom

    def _sample_visible_future_prefix_frames(
        self,
        *,
        device: torch.device,
        max_available_frames: int,
        max_action_future_tokens: int,
    ) -> int:
        max_prefix = max(0, min(int(max_available_frames), int(max_action_future_tokens)))
        if max_prefix <= 0 or len(self.prefix_visible_future_values) == 0:
            return 0

        merged_values: list[int] = []
        merged_probs: list[float] = []
        for raw_value, raw_prob in zip(self.prefix_visible_future_values, self.prefix_visible_future_probs):
            prob = float(raw_prob)
            if prob <= 0.0:
                continue
            value = min(max(int(raw_value), 0), max_prefix)
            if merged_values and merged_values[-1] == value:
                merged_probs[-1] += prob
            else:
                merged_values.append(value)
                merged_probs.append(prob)
        if not merged_values:
            return 0

        probs = torch.tensor(merged_probs, device=device, dtype=torch.float32)
        probs = probs / probs.sum().clamp_min(1e-8)
        sampled_index = int(torch.multinomial(probs, 1).item())
        return int(merged_values[sampled_index])

    def _denormalize_action_for_loss(self, action: torch.Tensor) -> torch.Tensor:
        action = action.to(device=self.device, dtype=torch.float32)
        if self.action_norm_mode == "none":
            return action
        if self.action_norm_mode == "epona_relative" and action.shape[-1] >= 3:
            pose = denormalize_epona_relative_pose(action[..., :3])
            if action.shape[-1] == 3:
                return pose
            out = action.clone()
            out[..., :3] = pose
            return out
        if self.action_norm_mode == "diffusiondrive_ego" and action.shape[-1] >= 3:
            pose = denormalize_diffusiondrive_ego_pose(action[..., :3])
            if action.shape[-1] == 3:
                return pose
            out = action.clone()
            out[..., :3] = pose
            return out
        if self.norm_tensors is None:
            return action
        return denormalize_action(action, self.norm_tensors, mode=self.action_norm_mode)

    def _normalize_action_for_loss(self, action: torch.Tensor) -> torch.Tensor:
        action = action.to(device=self.device, dtype=torch.float32)
        if self.action_norm_mode == "none":
            return action
        if self.action_norm_mode == "epona_relative" and action.shape[-1] >= 3:
            pose = normalize_epona_relative_pose(action[..., :3])
            if action.shape[-1] == 3:
                return pose
            out = action.clone()
            out[..., :3] = pose
            return out
        if self.action_norm_mode == "diffusiondrive_ego" and action.shape[-1] >= 3:
            pose = normalize_diffusiondrive_ego_pose(action[..., :3])
            if action.shape[-1] == 3:
                return pose
            out = action.clone()
            out[..., :3] = pose
            return out
        if self.norm_tensors is None:
            return action
        return normalize_action(action, self.norm_tensors, mode=self.action_norm_mode)

    def _compute_future_pose_losses(
        self,
        pred_action_norm: torch.Tensor,
        gt_action_norm: torch.Tensor,
        raw_action: torch.Tensor | None,
        history_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zero = pred_action_norm.new_tensor(0.0)
        if pred_action_norm.ndim < 3 or pred_action_norm.shape[-1] < 3:
            return zero, zero

        pred_action_pose = self._denormalize_action_for_loss(pred_action_norm)[..., :3]
        if isinstance(raw_action, torch.Tensor):
            gt_action_pose = raw_action.to(device=self.device, dtype=torch.float32)[..., :3]
        else:
            gt_action_pose = self._denormalize_action_for_loss(gt_action_norm)[..., :3]

        pred_traj = self._accumulate_action_with_anchor(pred_action_pose, history_tokens=history_tokens)
        gt_traj = self._accumulate_action_with_anchor(gt_action_pose, history_tokens=history_tokens)
        future_start = min(max(int(history_tokens), 0), int(pred_traj.shape[1]))
        pred_future = pred_traj[:, future_start:]
        gt_future = gt_traj[:, future_start:]
        if int(pred_future.shape[1]) <= 0:
            return zero, zero

        future_weights = self._build_action_token_weights(
            num_tokens=int(pred_future.shape[1]),
            history_tokens=0,
            device=pred_future.device,
            dtype=pred_future.dtype,
        )
        pred_future_lateral = pred_future[..., 1:3]
        gt_future_lateral = gt_future[..., 1:3]
        cumulative_residual = (pred_future_lateral - gt_future_lateral).abs()
        cumulative_loss = self._weighted_action_loss(cumulative_residual, future_weights)
        endpoint_loss = F.l1_loss(pred_future_lateral[:, -1], gt_future_lateral[:, -1], reduction="mean")
        return cumulative_loss, endpoint_loss

    def _wrap_angle(self, angle: torch.Tensor) -> torch.Tensor:
        return torch.atan2(torch.sin(angle), torch.cos(angle))

    def _generate_profile_from_derivatives(
        self,
        initial_condition: torch.Tensor,
        derivatives: torch.Tensor,
        discretization_time: float,
    ) -> torch.Tensor:
        cumsum = torch.cumsum(derivatives * float(discretization_time), dim=-1)
        zeros = torch.zeros_like(cumsum[..., :1])
        return initial_condition[..., None] + torch.cat([zeros, cumsum], dim=-1)

    def _banded_difference_matrix(self, rows: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        eye = torch.eye(rows, device=device, dtype=dtype)
        mat = torch.zeros((rows, rows + 1), device=device, dtype=dtype)
        mat[:, 1:] = eye
        mat[:, :-1] = -eye
        return mat

    def _reference_velocity_curvature_profiles(
        self,
        poses: torch.Tensor,
        discretization_time: float,
        jerk_penalty: float = 1e-4,
        curvature_rate_penalty: float = 1e-2,
        initial_curvature_penalty: float = 1e-10,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if poses.ndim != 3 or poses.shape[1] < 3 or poses.shape[-1] != 3:
            raise ValueError(f"Expected reference poses shape [B, T, 3], got {tuple(poses.shape)}")

        poses = poses.to(dtype=torch.float32)
        batch_size = int(poses.shape[0])
        num_displacements = int(poses.shape[1]) - 1
        device = poses.device
        dtype = poses.dtype
        dt = float(discretization_time)

        pose_diff = poses[:, 1:] - poses[:, :-1]
        xy_displacements = pose_diff[..., :2]
        heading_displacements = self._wrap_angle(pose_diff[..., 2])
        heading_profile = poses[:, :-1, 2]

        y = xy_displacements.reshape(batch_size, -1)
        a_column = torch.stack([torch.cos(heading_profile), torch.sin(heading_profile)], dim=-1).reshape(
            batch_size,
            -1,
        )

        base_a_matrix = a_column[..., None].repeat(1, 1, num_displacements) * (dt**2)
        a_matrix = torch.cat([a_column[..., None] * dt, base_a_matrix[..., 1:]], dim=-1)
        upper_mask = torch.triu(
            torch.ones((num_displacements, num_displacements), device=device, dtype=torch.bool),
            diagonal=1,
        ).repeat_interleave(2, dim=0)
        a_matrix = a_matrix.masked_fill(upper_mask[None], 0.0)

        banded = self._banded_difference_matrix(num_displacements - 2, device=device, dtype=dtype)
        r_matrix = torch.cat([torch.zeros((banded.shape[0], 1), device=device, dtype=dtype), banded], dim=-1)
        r_matrix = r_matrix[None].expand(batch_size, -1, -1)

        a_t = a_matrix.transpose(1, 2)
        r_t = r_matrix.transpose(1, 2)
        lhs = a_t.bmm(a_matrix) + float(jerk_penalty) * r_t.bmm(r_matrix)
        rhs = a_t.bmm(y[..., None])
        solution = torch.linalg.pinv(lhs).bmm(rhs).squeeze(-1)
        initial_velocity = solution[:, 0]
        acceleration_profile = solution[:, 1:]
        velocity_profile = self._generate_profile_from_derivatives(
            initial_velocity,
            acceleration_profile,
            discretization_time=dt,
        )

        dim = int(heading_displacements.shape[1])
        tri = torch.tril(torch.ones((dim, dim), device=device, dtype=dtype))
        curvature_base = tri[None].repeat(batch_size, 1, 1)
        curvature_col0 = velocity_profile[..., None] * dt
        curvature_row_scale = torch.cat(
            [
                torch.ones((batch_size, 1), device=device, dtype=dtype),
                velocity_profile[:, 1:] * (dt**2),
            ],
            dim=1,
        )[..., None]
        curvature_rest = curvature_base[:, :, 1:] * curvature_row_scale
        curvature_a = torch.cat([curvature_col0, curvature_rest], dim=-1)

        q_matrix = float(curvature_rate_penalty) * torch.eye(dim, device=device, dtype=dtype)
        q_matrix[0, 0] = float(initial_curvature_penalty)
        q_matrix = q_matrix[None].expand(batch_size, -1, -1)
        curvature_a_t = curvature_a.transpose(1, 2)
        curvature_lhs = curvature_a_t.bmm(curvature_a) + q_matrix
        curvature_rhs = curvature_a_t.bmm(heading_displacements[..., None])
        curvature_solution = torch.linalg.pinv(curvature_lhs).bmm(curvature_rhs).squeeze(-1)
        initial_curvature = curvature_solution[:, 0]
        curvature_rate_profile = curvature_solution[:, 1:]
        curvature_profile = self._generate_profile_from_derivatives(
            initial_curvature,
            curvature_rate_profile,
            discretization_time=dt,
        )
        return velocity_profile, curvature_profile

    def _interpolate_soft_dac_reference_poses(self, pred_future: torch.Tensor) -> torch.Tensor:
        batch_size = int(pred_future.shape[0])
        zero_pose = pred_future.new_zeros((batch_size, 1, 3))
        source = torch.cat([zero_pose, pred_future[..., :3]], dim=1).to(dtype=torch.float32)
        num_targets = int(self.soft_dac_num_sim_poses) + 1
        target_times = torch.arange(num_targets, device=source.device, dtype=source.dtype) * float(self.soft_dac_sim_interval)
        source_pos = target_times / max(float(self.soft_dac_action_interval), 1e-6)
        lower = torch.floor(source_pos).to(dtype=torch.long).clamp(0, source.shape[1] - 1)
        upper = (lower + 1).clamp(0, source.shape[1] - 1)
        alpha = (source_pos - lower.to(dtype=source.dtype)).view(1, -1, 1)

        lower_pose = source[:, lower]
        upper_pose = source[:, upper]
        xy = lower_pose[..., :2] + alpha * (upper_pose[..., :2] - lower_pose[..., :2])
        yaw_delta = self._wrap_angle(upper_pose[..., 2] - lower_pose[..., 2])
        yaw = self._wrap_angle(lower_pose[..., 2] + alpha.squeeze(-1) * yaw_delta)
        return torch.cat([xy, yaw[..., None]], dim=-1)

    def _initial_soft_dac_state(self, reference_poses: torch.Tensor, batch_dict) -> torch.Tensor:
        batch_size = int(reference_poses.shape[0])
        states = reference_poses.new_zeros((batch_size, 11))
        states[:, :3] = reference_poses[:, 0, :3]

        state_raw = batch_dict.get("state_raw", None)
        if isinstance(state_raw, torch.Tensor) and state_raw.ndim >= 3 and state_raw.shape[-1] >= 8:
            ego_state = state_raw[:, -1].to(device=reference_poses.device, dtype=reference_poses.dtype)
            states[:, 3] = ego_state[:, 4]
            states[:, 4] = ego_state[:, 5]
            states[:, 5] = ego_state[:, 6]
            states[:, 6] = ego_state[:, 7]
        else:
            first_delta = reference_poses[:, 1, :2] - reference_poses[:, 0, :2]
            states[:, 3] = torch.linalg.norm(first_delta, dim=-1) / max(float(self.soft_dac_sim_interval), 1e-6)
        return states

    def _lateral_lqr_command(
        self,
        initial_lateral_state: torch.Tensor,
        velocity_profile: torch.Tensor,
        curvature_profile: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = int(velocity_profile.shape[0])
        horizon = int(self.soft_dac_tracking_horizon)
        dt = float(self.soft_dac_sim_interval)
        device = velocity_profile.device
        dtype = velocity_profile.dtype

        eye = torch.eye(3, device=device, dtype=dtype).expand(batch_size, -1, -1)
        in_matrix = torch.zeros((batch_size, 3, 1), device=device, dtype=dtype)
        in_matrix[:, 2, 0] = dt
        a_matrix = eye.clone()
        b_matrix = torch.zeros((batch_size, 3, 1), device=device, dtype=dtype)
        g_vector = torch.zeros((batch_size, 3), device=device, dtype=dtype)

        for step in range(horizon):
            step_matrix = eye.clone()
            step_matrix[:, 0, 1] = velocity_profile[:, step] * dt
            step_matrix[:, 1, 2] = velocity_profile[:, step] * dt / max(float(self.ego_wheel_base), 1e-6)

            affine = torch.zeros((batch_size, 3), device=device, dtype=dtype)
            affine[:, 1] = -velocity_profile[:, step] * curvature_profile[:, step] * dt

            a_matrix = step_matrix.bmm(a_matrix)
            b_matrix = step_matrix.bmm(b_matrix) + in_matrix
            g_vector = step_matrix.bmm(g_vector[..., None]).squeeze(-1) + affine

        raw_state_error = a_matrix.bmm(initial_lateral_state[..., None]).squeeze(-1) + g_vector
        state_error = torch.stack(
            [
                raw_state_error[:, 0],
                self._wrap_angle(raw_state_error[:, 1]),
                self._wrap_angle(raw_state_error[:, 2]),
            ],
            dim=-1,
        )

        q_diag = initial_lateral_state.new_tensor([1.0, 10.0, 0.0])
        bt_q = b_matrix.transpose(1, 2) * q_diag.view(1, 1, 3)
        denom = bt_q.bmm(b_matrix).squeeze(-1).squeeze(-1) + 1.0
        tail = bt_q.bmm(state_error[..., None]).squeeze(-1).squeeze(-1)
        return -tail / denom.clamp_min(1e-6)

    def _simulate_soft_dac_official_lqr(self, pred_future: torch.Tensor, batch_dict) -> torch.Tensor:
        reference_poses = self._interpolate_soft_dac_reference_poses(pred_future)
        velocity_profile, curvature_profile = self._reference_velocity_curvature_profiles(
            reference_poses,
            discretization_time=float(self.soft_dac_sim_interval),
        )

        current_state = self._initial_soft_dac_state(reference_poses, batch_dict)
        simulated = [current_state[:, :3]]
        dt = float(self.soft_dac_sim_interval)
        horizon = int(self.soft_dac_tracking_horizon)
        num_steps = int(self.soft_dac_num_sim_poses)

        for time_idx in range(1, num_steps + 1):
            current_idx = time_idx - 1
            reference_state = reference_poses[:, current_idx]
            x_errors = current_state[:, 0] - reference_state[:, 0]
            y_errors = current_state[:, 1] - reference_state[:, 1]
            reference_heading = reference_state[:, 2]
            lateral_error = -x_errors * torch.sin(reference_heading) + y_errors * torch.cos(reference_heading)
            heading_error = self._wrap_angle(current_state[:, 2] - reference_heading)
            initial_lateral_state = torch.stack([lateral_error, heading_error, current_state[:, 7]], dim=-1)
            initial_velocity = current_state[:, 3]

            reference_idx = min(current_idx + horizon, int(velocity_profile.shape[1]) - 1)
            reference_velocity = velocity_profile[:, reference_idx]
            reference_length = max(reference_idx - current_idx, 0)
            curvature_window = current_state.new_zeros((current_state.shape[0], horizon))
            if reference_length > 0:
                curvature_window[:, :reference_length] = curvature_profile[:, current_idx:reference_idx]
            curvature_window[:, reference_length:] = curvature_profile[:, reference_idx : reference_idx + 1]

            stopping_mask = (reference_velocity <= 0.2) & (initial_velocity <= 0.2)
            stopping_accel = -0.5 * (initial_velocity - reference_velocity)
            lqr_accel = -(
                (horizon * dt) * 10.0 * (initial_velocity - reference_velocity)
            ) / ((horizon * dt) ** 2 * 10.0 + 1.0)
            accel_cmd = torch.where(stopping_mask, stopping_accel, lqr_accel)

            repeated_accel = accel_cmd[:, None].expand(-1, horizon)
            velocity_window = self._generate_profile_from_derivatives(
                initial_velocity,
                repeated_accel,
                discretization_time=dt,
            )[:, :horizon]
            lqr_steering_rate = self._lateral_lqr_command(initial_lateral_state, velocity_window, curvature_window)
            steering_rate_cmd = torch.where(stopping_mask, torch.zeros_like(lqr_steering_rate), lqr_steering_rate)

            accel = current_state[:, 5]
            steering_angle = current_state[:, 7]
            ideal_steering_angle = dt * steering_rate_cmd + steering_angle
            updated_accel = dt / (dt + 0.2) * (accel_cmd - accel) + accel
            updated_steering = dt / (dt + 0.05) * (ideal_steering_angle - steering_angle) + steering_angle
            updated_steering_rate = (updated_steering - steering_angle) / dt

            state_dot_x = current_state[:, 3] * torch.cos(current_state[:, 2])
            state_dot_y = current_state[:, 3] * torch.sin(current_state[:, 2])
            state_dot_heading = (
                current_state[:, 3]
                * torch.tan(updated_steering)
                / max(float(self.ego_wheel_base), 1e-6)
            )
            next_x = current_state[:, 0] + state_dot_x * dt
            next_y = current_state[:, 1] + state_dot_y * dt
            next_heading = self._wrap_angle(current_state[:, 2] + state_dot_heading * dt)
            next_velocity_x = current_state[:, 3] + updated_accel * dt
            next_velocity_y = torch.zeros_like(next_velocity_x)
            next_accel_x = updated_accel
            next_accel_y = torch.zeros_like(next_velocity_x)
            next_steering = torch.clamp(
                updated_steering + updated_steering_rate * dt,
                -np.pi / 3.0,
                np.pi / 3.0,
            )
            next_steering_rate = updated_steering_rate
            next_angular_velocity = (
                next_velocity_x * torch.tan(next_steering) / max(float(self.ego_wheel_base), 1e-6)
            )
            next_angular_accel = (next_angular_velocity - current_state[:, 9]) / dt
            current_state = torch.stack(
                [
                    next_x,
                    next_y,
                    next_heading,
                    next_velocity_x,
                    next_velocity_y,
                    next_accel_x,
                    next_accel_y,
                    next_steering,
                    next_steering_rate,
                    next_angular_velocity,
                    next_angular_accel,
                ],
                dim=-1,
            )
            simulated.append(current_state[:, :3])

        return torch.stack(simulated, dim=1)

    def _rear_axle_poses_to_corners(self, poses: torch.Tensor) -> torch.Tensor:
        if poses.ndim < 3 or poses.shape[-1] < 3:
            raise ValueError(f"Expected poses shape [B, T, 3], got {tuple(poses.shape)}")

        x = poses[..., 0]
        y = poses[..., 1]
        yaw = poses[..., 2]
        cos_yaw = torch.cos(yaw)
        sin_yaw = torch.sin(yaw)

        center_x = x + self.ego_rear_axle_to_center * cos_yaw
        center_y = y + self.ego_rear_axle_to_center * sin_yaw

        offsets = poses.new_tensor(
            [
                [self.ego_half_length, self.ego_half_width],
                [self.ego_half_length, -self.ego_half_width],
                [-self.ego_half_length, self.ego_half_width],
                [-self.ego_half_length, -self.ego_half_width],
            ],
            dtype=poses.dtype,
        )
        dx = offsets[:, 0]
        dy = offsets[:, 1]
        corners_x = center_x[..., None] + cos_yaw[..., None] * dx - sin_yaw[..., None] * dy
        corners_y = center_y[..., None] + sin_yaw[..., None] * dx + cos_yaw[..., None] * dy
        return torch.stack([corners_x, corners_y], dim=-1)

    def _compute_soft_dac_loss(
        self,
        pred_action_norm: torch.Tensor,
        history_tokens: int,
        batch_dict,
    ) -> torch.Tensor:
        zero = pred_action_norm.new_tensor(0.0)
        soft_dac_field = batch_dict.get("soft_dac_field", None)
        soft_dac_field_bounds = batch_dict.get("soft_dac_field_bounds", None)
        if soft_dac_field is None or soft_dac_field_bounds is None:
            if self.soft_dac_loss_weight > 0.0 and not self._warned_missing_soft_dac_field:
                print("soft DAC loss is enabled, but batch is missing soft_dac_field / soft_dac_field_bounds; skipping.")
                self._warned_missing_soft_dac_field = True
            return zero

        pred_action_pose = self._denormalize_action_for_loss(pred_action_norm)[..., :3]
        pred_traj = self._accumulate_action_with_anchor(pred_action_pose, history_tokens=history_tokens)
        future_start = min(max(int(history_tokens), 0), int(pred_traj.shape[1]))
        pred_future = pred_traj[:, future_start:]
        if int(pred_future.shape[1]) <= 0:
            return zero

        if self.soft_dac_simulator in {"official_lqr", "pdm_lqr"}:
            dac_poses = self._simulate_soft_dac_official_lqr(pred_future, batch_dict)[:, 1:]
        else:
            dac_poses = pred_future

        corners = self._rear_axle_poses_to_corners(dac_poses)

        if soft_dac_field.ndim == 3:
            soft_dac_field = soft_dac_field[:, None]
        soft_dac_field = soft_dac_field.to(device=pred_action_norm.device, dtype=torch.float32)
        soft_dac_field_bounds = soft_dac_field_bounds.to(device=pred_action_norm.device, dtype=torch.float32)

        x_min = soft_dac_field_bounds[:, 0].view(-1, 1, 1)
        x_max = soft_dac_field_bounds[:, 1].view(-1, 1, 1)
        y_min = soft_dac_field_bounds[:, 2].view(-1, 1, 1)
        y_max = soft_dac_field_bounds[:, 3].view(-1, 1, 1)
        x_denom = (x_max - x_min).clamp_min(1e-6)
        y_denom = (y_max - y_min).clamp_min(1e-6)

        norm_x = 2.0 * (corners[..., 0] - x_min) / x_denom - 1.0
        norm_y = 2.0 * (corners[..., 1] - y_min) / y_denom - 1.0
        sample_grid = torch.stack([norm_x, norm_y], dim=-1).reshape(corners.shape[0], -1, 1, 2)
        sampled_sdf = F.grid_sample(
            soft_dac_field,
            sample_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).reshape(corners.shape[0], dac_poses.shape[1], 4)

        in_bounds = (
            (corners[..., 0] >= x_min)
            & (corners[..., 0] <= x_max)
            & (corners[..., 1] >= y_min)
            & (corners[..., 1] <= y_max)
        )
        sampled_sdf = torch.where(
            in_bounds,
            sampled_sdf,
            sampled_sdf.new_full(sampled_sdf.shape, -self.soft_dac_oob_distance),
        )

        penalty = self.soft_dac_temperature * F.softplus(
            (self.soft_dac_safe_margin - sampled_sdf) / self.soft_dac_temperature
        )
        if self.soft_dac_aggregation in {"logmeanexp", "softmax"}:
            flat_penalty = penalty.reshape(penalty.shape[0], -1)
            num_terms = max(int(flat_penalty.shape[1]), 1)
            scaled = flat_penalty / self.soft_dac_agg_temperature
            return self.soft_dac_agg_temperature * (
                torch.logsumexp(scaled, dim=-1) - float(np.log(num_terms))
            ).mean()
        if self.soft_dac_aggregation in {"max", "amax"}:
            return penalty.reshape(penalty.shape[0], -1).amax(dim=-1).mean()
        return penalty.mean()

    def _absolute_poses_to_relative_actions(self, poses: torch.Tensor) -> torch.Tensor:
        if poses.ndim < 3 or poses.shape[-1] < 3:
            raise ValueError(f"Expected poses shape [B, T, 3], got {tuple(poses.shape)}")
        zero_pose = poses.new_zeros((poses.shape[0], 1, 3))
        sequence = torch.cat([zero_pose, poses[..., :3]], dim=1)
        prev = sequence[:, :-1]
        nxt = sequence[:, 1:]
        delta_x = nxt[..., 0] - prev[..., 0]
        delta_y = nxt[..., 1] - prev[..., 1]
        prev_yaw = prev[..., 2]
        cos_yaw = torch.cos(prev_yaw)
        sin_yaw = torch.sin(prev_yaw)
        local_dx = cos_yaw * delta_x + sin_yaw * delta_y
        local_dy = -sin_yaw * delta_x + cos_yaw * delta_y
        local_dyaw = self._wrap_angle(nxt[..., 2] - prev_yaw)
        return torch.stack([local_dx, local_dy, local_dyaw], dim=-1)

    def _downsample_simulated_poses_to_action_rate(self, simulated_poses: torch.Tensor, num_actions: int) -> torch.Tensor:
        if simulated_poses.ndim < 3 or simulated_poses.shape[-1] < 3:
            raise ValueError(f"Expected simulated poses shape [B, T, 3], got {tuple(simulated_poses.shape)}")
        stride = int(self.sim_alignment_downsample_stride)
        if stride <= 0:
            stride = max(
                1,
                int(round(float(self.soft_dac_action_interval) / max(float(self.soft_dac_sim_interval), 1e-6))),
            )
        max_actions = min(int(num_actions), max((int(simulated_poses.shape[1]) - 1) // stride, 0))
        if max_actions <= 0:
            return simulated_poses[:, :0, :3]
        indices = torch.arange(
            stride,
            stride * (max_actions + 1),
            stride,
            device=simulated_poses.device,
            dtype=torch.long,
        )
        return simulated_poses.index_select(1, indices)[..., :3]

    def _compute_sim_alignment_loss(
        self,
        pred_action_norm: torch.Tensor,
        gt_action_norm: torch.Tensor,
        raw_action: torch.Tensor | None,
        history_tokens: int,
        batch_dict,
    ) -> torch.Tensor:
        zero = pred_action_norm.new_tensor(0.0)
        if self.soft_dac_simulator not in {"official_lqr", "pdm_lqr"}:
            return zero
        if pred_action_norm.ndim < 3 or pred_action_norm.shape[-1] < 3:
            return zero

        pred_action_pose = self._denormalize_action_for_loss(pred_action_norm)[..., :3]
        if isinstance(raw_action, torch.Tensor):
            gt_action_pose = raw_action.to(device=self.device, dtype=torch.float32)[..., :3]
        else:
            gt_action_pose = self._denormalize_action_for_loss(gt_action_norm)[..., :3]

        pred_traj = self._accumulate_action_with_anchor(pred_action_pose, history_tokens=history_tokens)
        gt_traj = self._accumulate_action_with_anchor(gt_action_pose, history_tokens=history_tokens)
        future_start = min(max(int(history_tokens), 0), int(pred_traj.shape[1]), int(gt_traj.shape[1]))
        pred_future = pred_traj[:, future_start:]
        gt_future = gt_traj[:, future_start:]
        num_actions = min(int(pred_future.shape[1]), int(gt_future.shape[1]))
        if num_actions <= 0:
            return zero

        pred_sim = self._simulate_soft_dac_official_lqr(pred_future[:, :num_actions], batch_dict)
        with torch.no_grad():
            gt_sim = self._simulate_soft_dac_official_lqr(gt_future[:, :num_actions].detach(), batch_dict)
        pred_sim_8 = self._downsample_simulated_poses_to_action_rate(pred_sim, num_actions=num_actions)
        gt_sim_8 = self._downsample_simulated_poses_to_action_rate(gt_sim, num_actions=num_actions)
        num_tokens = min(int(pred_sim_8.shape[1]), int(gt_sim_8.shape[1]))
        if num_tokens <= 0:
            return zero

        pred_rel = self._absolute_poses_to_relative_actions(pred_sim_8[:, :num_tokens])
        gt_rel = self._absolute_poses_to_relative_actions(gt_sim_8[:, :num_tokens])
        pred_rel_norm = self._normalize_action_for_loss(pred_rel)
        gt_rel_norm = self._normalize_action_for_loss(gt_rel).detach()
        residual = F.smooth_l1_loss(
            pred_rel_norm,
            gt_rel_norm,
            beta=float(self.sim_alignment_smooth_l1_beta),
            reduction="none",
        )
        token_weights = self._build_action_token_weights(
            num_tokens=num_tokens,
            history_tokens=0,
            device=residual.device,
            dtype=residual.dtype,
        )
        return self._weighted_action_loss(residual, token_weights)

    def _accumulate_action_with_anchor(self, action: torch.Tensor, history_tokens: int) -> torch.Tensor:
        if action.ndim < 3 or action.shape[-1] < 3:
            return action
        history_tokens = int(history_tokens)
        if history_tokens <= 0 or history_tokens > int(action.shape[1]):
            return accumulate_relative_pose_sequence(action)

        out = action.new_zeros(action.shape)
        anchor_idx = history_tokens - 1

        # History tokens are backward adjacent increments; integrate backward from current token.
        for i in range(anchor_idx - 1, -1, -1):
            dx = action[:, i, 0]
            dy = action[:, i, 1]
            dtheta = action[:, i, 2]
            next_x = out[:, i + 1, 0].clone()
            next_y = out[:, i + 1, 1].clone()
            theta_next = out[:, i + 1, 2].clone()
            theta_i = torch.atan2(torch.sin(theta_next + dtheta), torch.cos(theta_next + dtheta))
            cos_t = torch.cos(theta_i)
            sin_t = torch.sin(theta_i)
            out[:, i, 0] = next_x + cos_t * dx - sin_t * dy
            out[:, i, 1] = next_y + sin_t * dx + cos_t * dy
            out[:, i, 2] = theta_i

        # Future tokens are forward adjacent increments; integrate forward from current token.
        for i in range(anchor_idx + 1, int(action.shape[1])):
            dx = action[:, i, 0]
            dy = action[:, i, 1]
            dtheta = action[:, i, 2]
            prev_x = out[:, i - 1, 0].clone()
            prev_y = out[:, i - 1, 1].clone()
            theta_prev = out[:, i - 1, 2].clone()
            cos_t = torch.cos(theta_prev)
            sin_t = torch.sin(theta_prev)
            out[:, i, 0] = prev_x + cos_t * dx - sin_t * dy
            out[:, i, 1] = prev_y + sin_t * dx + cos_t * dy
            out[:, i, 2] = torch.atan2(torch.sin(theta_prev + dtheta), torch.cos(theta_prev + dtheta))
        return out

    def _format_action_for_visualization(self, action: torch.Tensor, normalized: bool, rebase_index: int | None = None) -> torch.Tensor:
        if normalized:
            action = self._denormalize_action_for_visualization(action)
        else:
            action = action.detach().to(device=self.device, dtype=torch.float32)
        if self.action_norm_mode == "epona_relative":
            if rebase_index is not None:
                action = self._accumulate_action_with_anchor(action, history_tokens=int(rebase_index) + 1)
            else:
                action = accumulate_relative_pose_sequence(action)
        return action

    def _get_front_decode_size(self, batch_dict):
        front_image = batch_dict.get("visualization.front_image", None)
        if not isinstance(front_image, torch.Tensor):
            return None
        return int(front_image.shape[-1]), int(front_image.shape[-2])

    def _extract_front_video(self, images: torch.Tensor, batch_dict):
        front_image = batch_dict.get("visualization.front_image", None)
        if not isinstance(front_image, torch.Tensor):
            return None
        total_width = int(images.shape[-1])
        front_width = int(front_image.shape[-1])
        if front_width <= 0 or total_width < front_width:
            return None
        num_views = max(1, total_width // front_width)
        start = int(self.front_view_index) * front_width
        end = start + front_width
        if start < 0 or end > total_width or int(self.front_view_index) >= num_views:
            return None
        return images[..., start:end]

    def _extract_front_latents(self, latents: torch.Tensor, batch_dict):
        front_video = self._extract_front_video(batch_dict["images"], batch_dict)
        if front_video is None:
            return None
        total_width = int(batch_dict["images"].shape[-1])
        front_width = int(front_video.shape[-1])
        latent_total_width = int(latents.shape[-1])
        if total_width <= 0 or front_width <= 0 or latent_total_width <= 0:
            return None
        num_views = max(1, total_width // front_width)
        latent_view_width = latent_total_width // num_views
        start = int(self.front_view_index) * latent_view_width
        end = start + latent_view_width
        if start < 0 or end > latent_total_width or int(self.front_view_index) >= num_views:
            return None
        return latents[..., start:end]

    def _get_front_camera_meta(self, batch_dict):
        meta = batch_dict.get("visualization.front_camera_meta", None)
        if not isinstance(meta, dict):
            return None
        front_meta = {}
        for key, value in meta.items():
            if not isinstance(value, torch.Tensor):
                return None
            front_meta[key] = value[0].detach().cpu().numpy()
        return front_meta

    def _project_trajectory_to_front_image(self, action: np.ndarray, front_meta: dict[str, np.ndarray]) -> np.ndarray:
        if action.ndim != 2 or action.shape[-1] < 2:
            return np.zeros((0, 2), dtype=np.float32)
        points_ego = np.concatenate(
            [action[:, :2].astype(np.float32, copy=False), np.zeros((action.shape[0], 1), dtype=np.float32)],
            axis=1,
        )
        lidar_quat = np.asarray(front_meta["lidar2ego_rotation"], dtype=np.float32).reshape(-1)
        if lidar_quat.shape[0] == 4:
            lidar_to_ego = _quat_wxyz_to_matrix(lidar_quat)
        else:
            lidar_to_ego = np.eye(3, dtype=np.float32)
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

    def _log_front_trajectory_overlay(self, batch_dict, gt_action: torch.Tensor, pred_action: torch.Tensor) -> None:
        if not self.if_visualize() or not self.visualize_front_trajectory:
            return
        front_image = None
        images = batch_dict.get("images", None)
        if isinstance(images, torch.Tensor):
            front_video = self._extract_front_video(images, batch_dict)
            if isinstance(front_video, torch.Tensor) and front_video.ndim >= 5 and int(front_video.shape[1]) > 0:
                # Use the last clean history frame as background, independent from whether action history tokens exist.
                anchor_index = max(0, int(self.clean_prefix_frames) - 1)
                anchor_index = min(anchor_index, int(front_video.shape[1]) - 1)
                front_image = front_video[0, anchor_index]
        if not isinstance(front_image, torch.Tensor):
            fallback_front_image = batch_dict.get("visualization.front_image", None)
            if isinstance(fallback_front_image, torch.Tensor):
                front_image = fallback_front_image[0]
            else:
                return
        front_meta = self._get_front_camera_meta(batch_dict)
        if front_meta is None:
            return
        front_image = front_image.detach().float().cpu().clamp(-1.0, 1.0)
        front_image = ((front_image + 1.0) / 2.0).clamp(0.0, 1.0).permute(1, 2, 0).numpy()
        gt_xy = self._project_trajectory_to_front_image(gt_action[0].detach().cpu().numpy(), front_meta)
        pred_xy = self._project_trajectory_to_front_image(pred_action[0].detach().cpu().numpy(), front_meta)

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.imshow(front_image)
        if len(gt_xy) > 0:
            ax.plot(gt_xy[:, 0], gt_xy[:, 1], "-o", color="lime", linewidth=2, markersize=4, label="gt")
        if len(pred_xy) > 0:
            ax.plot(pred_xy[:, 0], pred_xy[:, 1], "-o", color="red", linewidth=2, markersize=4, label="pred")
        if len(gt_xy) > 0 or len(pred_xy) > 0:
            ax.legend(loc="lower right")
        ax.set_title("Front Camera Trajectory Projection")
        ax.set_axis_off()
        plt.tight_layout()

        save_dir = os.path.join(self.view_dir, "images", "{}".format(self.cur_step))
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, "front_action_projection.png")
        fig.savefig(save_path)
        self._log_tensorboard_figure("action/front_action_projection", fig)
        plt.close(fig)

    def vae_decode(
        self,
        latents=None,
        prepend_latents=None,
        action=None,
        images=None,
        sign=None,
        return_tensor=False,
        fps=None,
        target_action=None,
        decode_size=None,
    ):
        if self.if_visualize():
            save_dir = os.path.join(self.view_dir, "images", "{}".format(self.cur_step))
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, "{}.mp4".format(sign))
            fps = int(self.video_fps if fps is None else fps)
            if latents is not None:
                latents = latents.to(self.vae.dtype)
                if self.use_4frame_reference_vae_alignment and latents.ndim == 5 and int(latents.shape[2]) > 0:
                    if prepend_latents is not None and int(prepend_latents.shape[2]) > 0:
                        prepend_latents = prepend_latents.to(device=latents.device, dtype=self.vae.dtype)
                        latents = torch.cat([prepend_latents, latents], dim=2)
                    else:
                        raise ValueError("prepend_latents is required to decode 4n+1-aligned VAE latents without duplicating L1")
                latents = self._resize_latents_for_visualization(latents, decode_size=decode_size)
                latents = latents / self.latents_std + self.latents_mean
                with torch.no_grad():
                    tensor_video = self.vae.decode(latents, return_dict=False)[0].detach()
                self._log_tensorboard_video(f"visual/{sign}", tensor_video, fps=fps)
                video = self.video_processor.postprocess_video(tensor_video, output_type='pil')[0]
                vis_images = video
                imageio.mimsave(save_path, vis_images, fps=fps)
                if return_tensor:
                    return tensor_video
                return vis_images
            if images is not None:
                image_tensor = images.detach().float().cpu()
                if image_tensor.ndim == 4:
                    image_tensor = image_tensor.unsqueeze(0)
                if image_tensor.ndim != 5:
                    raise ValueError(f"Expected images as [B, T, C, H, W] or [T, C, H, W], got {tuple(image_tensor.shape)}")
                self._log_tensorboard_video(f"visual/{sign}", image_tensor.permute(0, 2, 1, 3, 4).contiguous(), fps=fps)
                frames = ((image_tensor[0].clamp(-1.0, 1.0) + 1.0) / 2.0 * 255.0).round().to(torch.uint8)
                frames = [Image.fromarray(frame.permute(1, 2, 0).numpy()) for frame in frames]
                imageio.mimsave(save_path, frames, fps=fps)
                return image_tensor
            if action is not None:
                # action: [B, T, D]
                action = action.float().detach().cpu().numpy()
                target_np = None if target_action is None else target_action.float().detach().cpu().numpy()
                T = action.shape[1]
                plot_dims = min(int(action.shape[2]), 32)
                cols = 4
                rows = (plot_dims + cols - 1) // cols
                fig = plt.figure(figsize=(cols * 3, max(1, rows) * 2.5))
                # plot sub plots with [D, T]
                dim_names = ["x", "y", "yaw"]
                for i in range(plot_dims):
                    plt.subplot(rows, cols, i + 1)
                    if target_np is not None:
                        plt.plot(range(T), target_np[0, :, i], label="gt", color="lime")
                    plt.plot(range(T), action[0, :, i], label="pred" if target_np is not None else sign, color="red" if target_np is not None else None)
                    if i < len(dim_names):
                        plt.title(dim_names[i])
                    else:
                        plt.title("Dim {}".format(i))
                    if target_np is not None and i == 0:
                        plt.legend()
                plt.tight_layout()
                self._log_tensorboard_figure(f"action/{sign}", fig)
                save_path = os.path.join(save_dir, "{}.png".format(sign))
                plt.savefig(save_path)
                plt.close(fig)
                return action

    def _resize_latents_for_visualization(self, latents: torch.Tensor, decode_size=None) -> torch.Tensor:
        if decode_size is None:
            decode_size = self.visual_decode_size
        if decode_size is None:
            return latents
        if latents.ndim != 5:
            return latents
        target_width, target_height = decode_size
        target_latent_h = max(1, int(target_height) // int(self.vae_scale_factor_spatial))
        target_latent_w = max(1, int(target_width) // int(self.vae_scale_factor_spatial))
        _, _, _, current_h, current_w = latents.shape
        if current_h == target_latent_h and current_w == target_latent_w:
            return latents
        b, c, t, _, _ = latents.shape
        latents_2d = latents.permute(0, 2, 1, 3, 4).reshape(b * t, c, current_h, current_w)
        latents_2d = F.interpolate(
            latents_2d,
            size=(target_latent_h, target_latent_w),
            mode="bilinear",
            align_corners=False,
        )
        return latents_2d.reshape(b, t, c, target_latent_h, target_latent_w).permute(0, 2, 1, 3, 4).contiguous()



def process_transformer(transformer, transformer_cfg):
    in_channels = transformer_cfg.get('in_channels', transformer.config.in_channels)
    if transformer.config.in_channels != in_channels:
        assert False
    num_checkpointing = transformer_cfg.get('num_checkpointing', None)
    if num_checkpointing is not None:
        transformer.enable_gradient_checkpointing()
        transformer.num_checkpointing = num_checkpointing
    return transformer


def configure_transformer_token_modules(transformer, action_dim: int, state_dim: int):
    def _linear_matches(module, expected_in: int, expected_out: int) -> bool:
        return (
            isinstance(module, nn.Linear)
            and int(module.in_features) == int(expected_in)
            and int(module.out_features) == int(expected_out)
        )

    def _sequential_matches(module, linear_specs) -> bool:
        if not isinstance(module, nn.Sequential) or len(module) != 5:
            return False
        return (
            _linear_matches(module[0], *linear_specs[0])
            and isinstance(module[1], nn.GELU)
            and _linear_matches(module[2], *linear_specs[1])
            and isinstance(module[3], nn.GELU)
            and _linear_matches(module[4], *linear_specs[2])
        )

    action_dim = int(action_dim)
    state_dim = int(state_dim)
    inner_dim = transformer.config.num_attention_heads * transformer.config.attention_head_dim
    transformer.register_to_config(action_dim=action_dim, state_dim=state_dim)
    if not _sequential_matches(
        getattr(transformer, "action_encoder", None),
        [(action_dim, 128), (128, 256), (256, inner_dim)],
    ):
        transformer.action_encoder = nn.Sequential(
            nn.Linear(action_dim, 128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Linear(256, inner_dim),
        )
    if not _sequential_matches(
        getattr(transformer, "state_encoder", None),
        [(state_dim, 128), (128, 256), (256, inner_dim)],
    ):
        transformer.state_encoder = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Linear(256, inner_dim),
        )
    if not _sequential_matches(
        getattr(transformer, "action_decoder", None),
        [(inner_dim, 256), (256, 128), (128, action_dim)],
    ):
        transformer.action_decoder = nn.Sequential(
            nn.Linear(inner_dim, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, action_dim),
        )
    if not isinstance(getattr(transformer, "action_rope", None), WanRotaryPosEmbed1D):
        transformer.action_rope = WanRotaryPosEmbed1D(
            transformer.config.attention_head_dim,
            transformer.config.rope_max_seq_len,
        )
    return transformer

def get_model_path(model_name_or_path):
    if model_name_or_path is None or os.path.exists(model_name_or_path):
        return model_name_or_path
    if os.path.isabs(model_name_or_path):
        raise ValueError(f'{model_name_or_path} does not exist')
    model_dir = get_model_dir()
    model_path = os.path.join(model_dir, model_name_or_path)
    if os.path.exists(model_path):
        return model_path
    return get_huggingface_model_path(model_name_or_path)

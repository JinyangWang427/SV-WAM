import functools
import os

import torch
from diffusers.models import AutoencoderKLWan
from ..models.transformer_wa import WanTransformer3DModel, WanRotaryPosEmbed1D
from einops import rearrange
# svwam_nn removed; pretrained path used directly

from svwam_engine import Trainer, ModuleDict
import torch.nn as nn
from PIL import Image
import imageio
import numpy as np
import matplotlib.pyplot as plt
from diffusers.video_processor import VideoProcessor


def _downsample_first_frame_mask(first_frame_mask: torch.Tensor, patch_h: int, patch_w: int) -> torch.Tensor:
    token_h = int(first_frame_mask.shape[-2]) // int(patch_h)
    token_w = int(first_frame_mask.shape[-1]) // int(patch_w)
    cropped = first_frame_mask[..., : token_h * patch_h, : token_w * patch_w]
    return cropped[..., ::patch_h, ::patch_w]


class WATrainer(Trainer):
    def get_models(self, model_config):
        pretrained = model_config.pretrained
        self.flow_shift = model_config.flow_shift
        self.expand_timesteps = model_config.get("expand_timesteps", False)
        self.action_repeats = model_config.get("action_repeats", 1)
        self.state_repeats = model_config.get("state_repeats", 1)
        self.action_dim = int(model_config.get("action_dim", 14))
        self.state_dim = int(model_config.get("state_dim", self.action_dim))
        self.view_interval = 50
        self.view_dir = model_config.view_dir
        model = dict()
        # vae
        vae_pretrained = model_config.get('vae_pretrained', os.path.join(pretrained, 'vae'))
        vae_dtype = model.get('vae_dtype', self.dtype)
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
            transformer = WanTransformer3DModel.from_config(transformer_pretrained, torch_dtype=self.dtype)
        else:
            transformer = WanTransformer3DModel.from_pretrained(transformer_pretrained, torch_dtype=self.dtype)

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
        state = batch_dict['state']
        self.vae_decode(action=action, sign='input_action')
        if self.state_repeats > 1:
            state = state.repeat(1, self.state_repeats, 1)
        if self.action_repeats > 1:
            action = action.repeat(1, self.action_repeats, 1)
        # inputs
        visual_latents = self.forward_vae(images)
        self.vae_decode(latents=visual_latents, sign='input_visual')
        visual_noise = torch.randn_like(visual_latents)
        visual_target = visual_noise - visual_latents
        noisy_latents = visual_noise * sigma + visual_latents * (1 - sigma)
        action_sigma = sigma.squeeze(-1).squeeze(-1)
        action_noise = torch.randn_like(action)
        action_target = action_noise - action
        noisy_action = action_noise * action_sigma + action * (1 - action_sigma)
        # loss
        prompt_embeds = prompt_embeds.to(self.dtype)
        if 'ref_images' in batch_dict:
            if not self.expand_timesteps:
                ref_images = batch_dict['ref_images']
                ref_latents = self.forward_vae(ref_images)
                num_frames = images.shape[1]
                batch_size = ref_latents.shape[0]
                latent_height = ref_latents.shape[-2]
                latent_width = ref_latents.shape[-1]
                mask_lat_size = torch.ones(batch_size, 1, num_frames, latent_height, latent_width)
                mask_lat_size[:, :, list(range(1, num_frames))] = 0
                first_frame_mask = mask_lat_size[:, :, 0:1]
                first_frame_mask = torch.repeat_interleave(first_frame_mask, dim=2, repeats=self.vae_scale_factor_temporal)
                mask_lat_size = torch.concat([first_frame_mask, mask_lat_size[:, :, 1:, :]], dim=2)
                mask_lat_size = mask_lat_size.view(batch_size, -1, self.vae_scale_factor_temporal, latent_height,
                                                   latent_width)
                mask_lat_size = mask_lat_size.transpose(1, 2)
                mask_lat_size = mask_lat_size.to(ref_latents.device)
                condition = torch.concat([mask_lat_size, ref_latents], dim=1)
                noisy_latents = torch.concat([noisy_latents, condition], dim=1)
            else:
                num_latent_frames = visual_latents.shape[2]
                latent_height = visual_latents.shape[-2]
                latent_width = visual_latents.shape[-1]
                ref_images = batch_dict['ref_images'][:, :1]
                ref_latents = self.forward_vae(ref_images)
                first_frame_mask = torch.ones(
                    bs, 1, num_latent_frames, latent_height, latent_width, dtype=visual_latents.dtype, device=visual_latents.device
                )
                first_frame_mask[:, :, 0] = 0
                noisy_latents = (1 - first_frame_mask) * ref_latents + first_frame_mask * noisy_latents
                patch_h, patch_w = self.transformer_spatial_patch_size
                latent_token_mask = _downsample_first_frame_mask(first_frame_mask, patch_h, patch_w)
                temp_ts = (latent_token_mask * timestep[:, None, None, None, None]).reshape(bs, -1)
                # batch_size, seq_len
                timestep = temp_ts
        noisy_latents = noisy_latents.to(self.dtype)
        num_state_tokens = state.shape[1]
        num_action_tokens = action.shape[1]
        noise_t = timestep[:, -2:-1]
        extra_timestep = torch.zeros(bs, num_state_tokens + num_action_tokens, device=noisy_latents.device, dtype=noisy_latents.dtype)
        extra_timestep[:, num_state_tokens:] = noise_t
        noisy_action = noisy_action.to(self.dtype)
        state = state.to(self.dtype)
        visual_pred, action_pred = transformer(
            hidden_states=noisy_latents,
            timestep=timestep,
            encoder_hidden_states=prompt_embeds,
            return_dict=False,
            action=noisy_action,
            state=state,
            extra_timestep=extra_timestep,
        )
        if self.if_visualize():
            with torch.no_grad():
                pred_x0 = noisy_latents - visual_pred * sigma
                if self.expand_timesteps:
                    pred_x0 = (1 - first_frame_mask) * ref_latents + first_frame_mask * pred_x0
                self.vae_decode(latents=pred_x0, sign='pred_visual')
                pred_action = noisy_action - action_pred * action_sigma
                if self.action_repeats > 1:
                    pred_action = pred_action.reshape(bs, self.action_repeats, -1, self.action_dim)
                    pred_action = pred_action.mean(1)
                self.vae_decode(action=pred_action, sign='action_visual')
        visual_loss = (visual_pred.float() - visual_target.float()) ** 2
        visual_loss = visual_loss.mean()
        action_loss = (action_pred.float() - action_target.float()) ** 2
        action_loss = action_loss.mean()
        loss = {
            'visual_loss': visual_loss,
            'action_loss': action_loss,
        }
        return loss

    def forward_vae(self, images):
        images = images.to(self.vae.dtype)
        with torch.no_grad():
            images = rearrange(images, 'b t c h w -> b c t h w')
            latents = self.vae.encode(images).latent_dist.mode()
        latents = (latents - self.latents_mean) * self.latents_std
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

    def vae_decode(self, latents=None, action=None, images=None, sign=None, return_tensor=False):
        if self.if_visualize():
            save_dir = os.path.join(self.view_dir, "images", "{}".format(self.cur_step))
            os.makedirs(save_dir, exist_ok=True)
            save_path = os.path.join(save_dir, "{}.mp4".format(sign))
            if latents is not None:
                latents = latents.to(self.vae.dtype)
                latents = latents / self.latents_std + self.latents_mean
                with torch.no_grad():
                    tensor_video = self.vae.decode(latents, return_dict=False)[0].detach()
                video = self.video_processor.postprocess_video(tensor_video, output_type='pil')[0]
                vis_images = video
                imageio.mimsave(save_path, vis_images, fps=16)
                if return_tensor:
                    return tensor_video
                return vis_images
            if images is not None:
                image_tensor = images
                # [T, 3, H, W] to video
                images = (images + 1.0) / 2.0 * 255
                images = images.astype(np.uint8)
                images = [Image.fromarray(images[i]) for i in range(images.shape[0])]
                imageio.mimsave(save_path, images, fps=16)
                return image_tensor
            if action is not None:
                # action: [B, T, D]
                action = action.float().detach().cpu().numpy()
                T = action.shape[1]
                plot_dims = min(int(action.shape[2]), 32)
                cols = 4
                rows = (plot_dims + cols - 1) // cols
                fig = plt.figure(figsize=(cols * 3, max(1, rows) * 2.5))
                # plot sub plots with [D, T]
                for i in range(plot_dims):
                    plt.subplot(rows, cols, i + 1)
                    plt.plot(range(T), action[0, :, i])
                    plt.title("Dim {}".format(i))
                plt.tight_layout()
                save_path = os.path.join(save_dir, "{}.png".format(sign))
                plt.savefig(save_path)
                plt.close(fig)
                return action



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

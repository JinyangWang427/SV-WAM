import functools

import torch

from .wa_casual_trainer import CasualWATrainer, _downsample_first_frame_mask, _get_frame_per_tokens
from .wa_trainer_pretrain import _as_dim_mask, _as_time_mask, masked_mse


class CasualWATrainerPretrain(CasualWATrainer):
    # For cross-embodiment training where action dimensions can be inconsistent across robots,
    # this trainer supports masking action dimensions (e.g. via `action_dim_mask`) when computing loss.
    def forward_step(self, batch_dict):
        transformer = functools.partial(self.model, "transformer")
        images = batch_dict["images"]
        bs = images.shape[0]
        prompt_embeds = batch_dict["prompt_embeds"]
        timestep, sigma = self.get_timestep_and_sigma(images.shape[0], images.ndim)
        action = batch_dict["action"]
        state = batch_dict["state"]

        if self.state_repeats > 1:
            state = state.repeat(1, self.state_repeats, 1)
        if self.action_repeats > 1:
            action = action.repeat(1, self.action_repeats, 1)

        visual_latents = self.forward_vae(images)
        visual_noise = torch.randn_like(visual_latents)
        visual_target = visual_noise - visual_latents
        noisy_latents = visual_noise * sigma + visual_latents * (1 - sigma)

        action_sigma = sigma.squeeze(-1).squeeze(-1)
        action_noise = torch.randn_like(action)
        action_target = action_noise - action
        noisy_action = action_noise * action_sigma + action * (1 - action_sigma)

        prompt_embeds = prompt_embeds.to(self.dtype)
        if "ref_images" in batch_dict:
            if not self.expand_timesteps:
                num_latent_frames = visual_latents.shape[2]
                latent_height = visual_latents.shape[-2]
                latent_width = visual_latents.shape[-1]
                ref_images = batch_dict["ref_images"]
                ref_latents = self.forward_vae(ref_images)[:, :, :1]
                first_frame_mask = torch.ones(
                    bs, 1, num_latent_frames, latent_height, latent_width, dtype=visual_latents.dtype, device=visual_latents.device
                )
                first_frame_mask[:, :, 0] = 0
                insert_noisy_latents = (1 - first_frame_mask) * ref_latents + first_frame_mask * noisy_latents
            else:
                num_latent_frames = visual_latents.shape[2]
                latent_height = visual_latents.shape[-2]
                latent_width = visual_latents.shape[-1]
                ref_images = batch_dict["ref_images"][:, :1]
                ref_latents = self.forward_vae(ref_images)
                first_frame_mask = torch.ones(
                    bs, 1, num_latent_frames, latent_height, latent_width, dtype=visual_latents.dtype, device=visual_latents.device
                )
                first_frame_mask[:, :, 0] = 0
                insert_noisy_latents = (1 - first_frame_mask) * ref_latents + first_frame_mask * noisy_latents
                patch_h, patch_w = self.transformer_spatial_patch_size
                latent_token_mask = _downsample_first_frame_mask(first_frame_mask, patch_h, patch_w)
                temp_ts = (latent_token_mask * timestep[:, None, None, None, None]).reshape(bs, -1)
                timestep = temp_ts
        else:
            raise ValueError("CasualWATrainerPretrain requires ref_images in batch_dict")

        insert_noisy_latents = insert_noisy_latents.to(self.dtype)
        num_state_tokens = state.shape[1]
        num_action_tokens = action.shape[1]
        noise_t = timestep[:, None] if timestep.ndim == 1 else timestep[:, -2:-1]

        noisy_action = noisy_action.to(self.dtype)
        state = state.to(self.dtype)

        ref_latents = insert_noisy_latents[:, :, :1]
        noisy_latents = insert_noisy_latents[:, :, 1:]
        patch_h, patch_w = self.transformer_spatial_patch_size
        frame_per_tokens = _get_frame_per_tokens(first_frame_mask, patch_h, patch_w)
        num_latent_tokens = frame_per_tokens * first_frame_mask.shape[2]
        timestep = torch.zeros(bs, num_state_tokens + num_action_tokens + num_latent_tokens, device=noisy_latents.device, dtype=noisy_latents.dtype)
        num_clean_latent_tokens = frame_per_tokens
        timestep[:, num_state_tokens + num_clean_latent_tokens:] = noise_t

        visual_pred, action_pred = transformer(
            ref_latents=ref_latents,
            noisy_latents=noisy_latents,
            timestep=timestep,
            encoder_hidden_states=prompt_embeds,
            return_dict=False,
            action=noisy_action,
            state=state,
        )

        visual_loss = ((visual_pred.float() - visual_target.float()) * first_frame_mask).pow(2).mean()

        dim_mask = None
        if "action_dim_mask" in batch_dict:
            dim_mask = _as_dim_mask(batch_dict["action_dim_mask"], batch_size=bs, seq_len=action.shape[1], dim=action.shape[2], device=action_pred.device)

        action_loss = masked_mse(action_pred.float(), action_target.float(), dim_mask=dim_mask, time_mask=None)

        return {
            "visual_loss": visual_loss,
            "action_loss": action_loss,
        }

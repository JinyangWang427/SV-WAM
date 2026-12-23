"""Action-only sampling without text encoding or future-video decoding."""
import torch
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from diffusers.utils.torch_utils import randn_tensor


class TrajectorySampler:
    def __init__(self, vae, transformer):
        self.vae = vae
        self.transformer = transformer
        self.scheduler = FlowMatchEulerDiscreteScheduler(shift=5.0)

    @torch.inference_mode()
    def __call__(self, history, state, prompt, *, steps, generator):
        device = history.device
        dtype = self.transformer.dtype
        # Preserve the checkpoint's historical VAE timeline and latent scaling.
        # Zero placeholders are not future observations or generated video.
        padding = history.new_zeros(1, 3, 8, history.shape[-2], history.shape[-1])
        condition = torch.cat([history[:, :, :1], history, padding], dim=2)
        latent = self.vae.encode(condition.to(self.vae.dtype)).latent_dist.mode().float()
        mean = torch.tensor(self.vae.config.latents_mean, device=device, dtype=latent.dtype).view(1, -1, 1, 1, 1)
        inverse_std = 1.0 / torch.tensor(self.vae.config.latents_std, device=device, dtype=latent.dtype).view(1, -1, 1, 1, 1)
        latent = ((latent - mean) * inverse_std)[:, :, 1:].contiguous()
        # Sample actions before video noise to preserve the checkpoint's draw order.
        action = randn_tensor((1, 12, 3), generator=generator, device=device, dtype=torch.float32)
        noise = randn_tensor(latent.shape, generator=generator, device=device, dtype=torch.float32)
        mask = torch.ones((1, 1, *latent.shape[2:]), device=device, dtype=torch.float32)
        mask[:, :, :1] = 0
        model_input = ((1 - mask) * latent + mask * noise).to(dtype)
        action = action.to(dtype)
        state = state.unsqueeze(0).to(dtype)
        prompt = prompt.to(device=device, dtype=dtype)
        patch_h, patch_w = self.transformer.config.patch_size[1:]
        reference_tokens = (latent.shape[-2] // patch_h) * (latent.shape[-1] // patch_w)
        self.scheduler.set_timesteps(steps, device=device)
        for timestep in self.scheduler.timesteps:
            # Preserve model-dtype rounding of the original action time tokens.
            action_time = torch.zeros((1, 12), device=device, dtype=dtype)
            action_time[:] = timestep
            clean_time = torch.zeros((1, state.shape[1] + reference_tokens), device=device, dtype=torch.float32)
            times = torch.cat([clean_time, action_time], dim=1)
            with self.transformer.cache_context('cond'):
                prediction = self.transformer(
                    ref_latents=model_input[:, :, :1], noisy_latents=model_input[:, :, 1:],
                    timestep=times, encoder_hidden_states=prompt, return_dict=False,
                    action=action, state=state, history_action_tokens=0,
                )
            action = self.scheduler.step(prediction, timestep, action, return_dict=False)[0]
        return action[0].float()

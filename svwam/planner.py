"""Load once, predict one local ego trajectory per six-view observation."""
import json
from pathlib import Path

import numpy as np
import torch
from diffusers.models import AutoencoderKLWan
from huggingface_hub import snapshot_download

from .models.transformer import CasualWorldActionTransformer
from .preprocessing import FUTURE_STEPS, decode_trajectory, prepare_images, prepare_state
from .sampling import TrajectorySampler

VAE_MODEL_ID = 'Wan-AI/Wan2.2-TI2V-5B-Diffusers'
ASSET_PATTERNS = ['transformer/*', 'norm_stats_autodrive_2hz_8action.json', 'autodrive_t5_embedding.pt']


def resolve_checkpoint(checkpoint):
    path = Path(checkpoint).expanduser()
    if path.is_dir():
        return path
    if path.is_absolute() or str(checkpoint).startswith('.'):
        raise FileNotFoundError(f'Checkpoint directory does not exist: {path}')
    return Path(snapshot_download(str(checkpoint), allow_patterns=ASSET_PATTERNS))


class SVWAMPlanner:
    """A single-observation, six-view trajectory planner (12 poses at 2 Hz)."""

    @classmethod
    def from_pretrained(cls, checkpoint, *, vae_model=VAE_MODEL_ID, device='cuda'):
        root = resolve_checkpoint(checkpoint)
        planner = cls()
        planner.device = torch.device(device)
        stats = json.loads((root / 'norm_stats_autodrive_2hz_8action.json').read_text())
        planner.state_stats = stats['norm_stats']['observation.state']
        embedding = torch.load(root / 'autodrive_t5_embedding.pt', map_location='cpu', weights_only=True)
        if isinstance(embedding, dict):
            embedding = embedding.get('t5_embedding', embedding.get('prompt_embeds'))
        if not isinstance(embedding, torch.Tensor) or embedding.ndim != 2 or embedding.shape[-1] != 4096 or not torch.isfinite(embedding).all():
            raise ValueError('Expected a finite T5 embedding [sequence,4096]')
        embedding = embedding[:64].float()
        planner.prompt = torch.nn.functional.pad(embedding, (0, 0, 0, 64-embedding.shape[0])).unsqueeze(0)
        vae = AutoencoderKLWan.from_pretrained(str(vae_model), subfolder='vae', torch_dtype=torch.bfloat16)
        transformer, loading = CasualWorldActionTransformer.from_pretrained(
            str(root / 'transformer'), torch_dtype=torch.bfloat16, output_loading_info=True,
        )
        for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'):
            if loading.get(key):
                raise ValueError(f'Checkpoint is incompatible: {key}={loading[key]}')
        if transformer.config.action_dim != 3 or transformer.config.state_dim != 8:
            raise ValueError('Expected the released 3D-action / 8D-state checkpoint')
        vae.eval().requires_grad_(False).to(planner.device)
        # Match the original explicit cast, including non-persistent RoPE
        # buffers which from_pretrained(torch_dtype=...) does not cast.
        transformer.to(dtype=torch.bfloat16).eval().requires_grad_(False).to(planner.device)
        planner.sampler = TrajectorySampler(vae, transformer)
        return planner

    @torch.inference_mode()
    def predict(self, images, ego_state, *, steps=10, seed=1234) -> np.ndarray:
        """Return float32 [12,3] x/y/heading in the current rear-axle frame.

        Images are four oldest-to-newest uint8 RGB frames per named camera;
        ego_state is [4,8] command4/vx/vy/ax/ay. Units are meters/radians.
        """
        if not isinstance(steps, int) or steps < 1:
            raise ValueError('steps must be a positive integer')
        history = prepare_images(images).to(self.device, dtype=torch.float32)
        state = prepare_state(ego_state, self.state_stats, self.device)
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        normalized = self.sampler(history, state, self.prompt, steps=steps, generator=generator)
        trajectory = decode_trajectory(normalized)
        if trajectory.shape != (FUTURE_STEPS, 3) or not torch.isfinite(trajectory).all():
            raise RuntimeError('Model returned an invalid trajectory')
        return trajectory.cpu().numpy().astype(np.float32, copy=False)

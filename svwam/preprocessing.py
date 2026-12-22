"""The fixed camera, state and trajectory contract of the released checkpoint."""
from collections.abc import Mapping

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

VIEW_KEYS = ('front_left', 'front', 'front_right', 'rear_right', 'rear', 'rear_left')
HISTORY_FRAMES = 4
FUTURE_STEPS = 12
INTERVAL_SECONDS = 0.5


def prepare_images(images: Mapping[str, object]) -> torch.Tensor:
    """RGB uint8 [4,H,W,3] per view -> float [1,3,4,224,2688]."""
    views = []
    for name in VIEW_KEYS:
        if name not in images:
            raise ValueError(f'Missing camera: {name}; required order is {VIEW_KEYS}')
        frames = torch.as_tensor(images[name])
        if frames.ndim != 4 or frames.shape[0] != HISTORY_FRAMES or frames.shape[-1] != 3:
            raise ValueError(f'{name} must be RGB [4,H,W,3], got {tuple(frames.shape)}')
        if frames.dtype != torch.uint8:
            raise ValueError(f'{name} must be uint8 RGB in [0,255], got {frames.dtype}')
        if frames.shape[1] == 0 or frames.shape[2] == 0:
            raise ValueError(f'{name} has an empty image dimension')
        frames = frames.cpu().permute(0, 3, 1, 2).float() / 255.0
        frames = F.resize(frames, [256, 455], InterpolationMode.BILINEAR, antialias=True)
        views.append(F.crop(frames, 16, 3, 224, 448))
    history = torch.cat(views, dim=-1).permute(1, 0, 2, 3).unsqueeze(0).contiguous()
    return history * 2.0 - 1.0


def prepare_state(ego_state: object, stats: dict, device: torch.device) -> torch.Tensor:
    """Normalize [command4,vx,vy,ax,ay], retaining native command bits."""
    state = torch.as_tensor(ego_state, device=device, dtype=torch.float32)
    if state.shape != (HISTORY_FRAMES, 8) or not torch.isfinite(state).all():
        raise ValueError('ego_state must be finite [4,8]: [command4,vx,vy,ax,ay]')
    minimum = torch.tensor(stats['min'][:8], device=device, dtype=torch.float32)
    maximum = torch.tensor(stats['max'][:8], device=device, dtype=torch.float32)
    if minimum.shape != (8,) or maximum.shape != (8,) or not torch.isfinite(minimum).all() or not torch.isfinite(maximum).all():
        raise ValueError('Normalization statistics must contain eight finite min/max values')
    if (maximum < minimum).any():
        raise ValueError('State normalization max must be >= min')
    normalized = (((state - minimum) / (maximum - minimum + 1e-8)) * 2 - 1).clamp(-1, 1)
    binary_prefix = 0
    for index in range(4):
        if torch.isclose(minimum[index], minimum.new_tensor(0.), atol=1e-6, rtol=0.) and torch.isclose(maximum[index], maximum.new_tensor(1.), atol=1e-6, rtol=0.):
            binary_prefix += 1
        else:
            break
    normalized[:, :binary_prefix] = state[:, :binary_prefix]
    return normalized


def decode_trajectory(normalized: torch.Tensor) -> torch.Tensor:
    """Checkpoint-relative increments -> poses in the current ego frame."""
    minimum = normalized.new_tensor([0., -0.5, -torch.pi / 180 * 8], dtype=torch.float32)
    span = normalized.new_tensor([8., 1., torch.pi / 180 * 16], dtype=torch.float32)
    increments = ((normalized.float() + 1) / 2) * span + minimum
    poses = torch.zeros_like(increments)
    x = increments.new_zeros(())
    y = increments.new_zeros(())
    heading = increments.new_zeros(())
    for index, (dx, dy, dh) in enumerate(increments):
        x = x + torch.cos(heading) * dx - torch.sin(heading) * dy
        y = y + torch.sin(heading) * dx + torch.cos(heading) * dy
        heading = torch.atan2(torch.sin(heading + dh), torch.cos(heading + dh))
        poses[index] = torch.stack([x, y, heading])
    return poses

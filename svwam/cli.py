"""One file-based inference command, shared by the script and console entry."""
import argparse
import json
from pathlib import Path

import numpy as np

from .planner import SVWAMPlanner, VAE_MODEL_ID
from .preprocessing import INTERVAL_SECONDS, VIEW_KEYS


def main():
    parser = argparse.ArgumentParser(description='Predict a 12-pose SV-WAM trajectory from six-view history.')
    parser.add_argument('--checkpoint', required=True, help='SV-WAM asset directory or Hugging Face repository ID')
    parser.add_argument('--vae', default=VAE_MODEL_ID, help='Wan Diffusers directory or model ID (only VAE is loaded)')
    parser.add_argument('--input', type=Path, required=True, help='NPZ containing six camera arrays and ego_state')
    parser.add_argument('--output', type=Path, required=True, help='Output .npy or .json path')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--seed', type=int, default=1234)
    args = parser.parse_args()
    if args.output.suffix.lower() not in ('.npy', '.json'):
        parser.error('--output must end with .npy or .json')
    with np.load(args.input, allow_pickle=False) as sample:
        missing = [key for key in (*VIEW_KEYS, 'ego_state') if key not in sample]
        if missing:
            parser.error(f'Missing NPZ arrays: {missing}')
        images = {name: sample[name] for name in VIEW_KEYS}
        state = sample['ego_state']
    planner = SVWAMPlanner.from_pretrained(args.checkpoint, vae_model=args.vae, device=args.device)
    trajectory = planner.predict(images, state, steps=args.steps, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() == '.npy':
        with args.output.open('wb') as stream:
            np.save(stream, trajectory)
    else:
        args.output.write_text(json.dumps({
            'poses': trajectory.tolist(), 'columns': ['x', 'y', 'heading'],
            'frame': 'current_ego_rear_axle', 'units': ['m', 'm', 'rad'],
            'time_seconds': [INTERVAL_SECONDS*(i+1) for i in range(len(trajectory))],
        }, indent=2) + '\n')
    print(f'Saved {trajectory.shape} trajectory to {args.output}')


if __name__ == '__main__':
    main()

"""Export four historical NAVSIM frames to the dataset-independent NPZ input."""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image

from svwam import VIEW_KEYS

CAMERAS = ('CAM_L0', 'CAM_F0', 'CAM_R0', 'CAM_R2', 'CAM_B0', 'CAM_L2')


def export_observation(metadata, sensor_root, frame_index, output):
    # NAVSIM metadata is a trusted dataset pickle, not the public planner input.
    with Path(metadata).open('rb') as stream:
        frames = pickle.load(stream)
    if frame_index < 3 or frame_index >= len(frames):
        raise ValueError('frame_index must have three preceding history frames')
    history = frames[frame_index-3:frame_index+1]
    times = np.asarray([frame['timestamp'] for frame in history], dtype=np.float64) / 1e6
    if not np.allclose(np.diff(times), 0.5, atol=0.02, rtol=0):
        raise ValueError('Expected oldest-to-newest 2 Hz NAVSIM frames')
    arrays = {}
    for name, camera in zip(VIEW_KEYS, CAMERAS):
        images = []
        for frame in history:
            cameras = {key.upper(): value for key, value in frame['cams'].items()}
            path = Path(sensor_root) / cameras[camera]['data_path']
            with Image.open(path) as image:
                images.append(np.asarray(image.convert('RGB'), dtype=np.uint8))
        arrays[name] = np.stack(images)
    arrays['ego_state'] = np.stack([
        np.concatenate([np.asarray(frame['driving_command']), np.asarray(frame['ego_dynamic_state'])])
        for frame in history
    ]).astype(np.float32)
    output = Path(output)
    if output.suffix != '.npz':
        raise ValueError('output must end with .npz')
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    output.with_suffix('.json').write_text(json.dumps({
        'log_name': history[-1]['log_name'], 'anchor_frame_index': frame_index,
        'token': history[-1]['token'], 'history_timestamps_seconds': times.tolist(),
        'camera_order': list(VIEW_KEYS), 'source_camera_order': list(CAMERAS),
    }, indent=2) + '\n')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata', type=Path, required=True, help='One trusted NAVSIM/OpenScene log .pkl')
    parser.add_argument('--sensor-root', type=Path, required=True, help='Directory containing paths stored in cams.data_path')
    parser.add_argument('--frame-index', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(export_observation(args.metadata, args.sensor_root, args.frame_index, args.output))


if __name__ == '__main__':
    main()

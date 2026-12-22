import tempfile
import json
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from svwam.planner import SVWAMPlanner, resolve_checkpoint
from svwam.preprocessing import VIEW_KEYS, decode_trajectory, prepare_images, prepare_state


class ObservationTests(unittest.TestCase):
    def images(self):
        return {name: np.full((4, 32, 64, 3), 20*i, dtype=np.uint8) for i, name in enumerate(VIEW_KEYS)}

    def test_view_order_and_rgb_range(self):
        result = prepare_images(self.images())
        self.assertEqual(tuple(result.shape), (1, 3, 4, 224, 2688))
        for i in range(6):
            expected = 20*i/255*2-1
            torch.testing.assert_close(result[..., i*448:(i+1)*448], torch.full_like(result[..., :448], expected))

    def test_missing_camera_is_rejected(self):
        images = self.images()
        del images['rear_left']
        with self.assertRaisesRegex(ValueError, 'rear_left'): prepare_images(images)

    def test_float_pixels_and_wrong_history_are_rejected(self):
        images = self.images()
        images['front'] = images['front'].astype(np.float32)
        with self.assertRaisesRegex(ValueError, 'uint8'): prepare_images(images)
        images['front'] = np.zeros((3, 32, 64, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, r'\[4,H,W,3\]'): prepare_images(images)

    def test_state_preserves_commands_and_clips_continuous_values(self):
        state = torch.tensor([[0, 1, 0, 0, 15, -20, 0, 5.]]).repeat(4, 1)
        stats = {'min':[0,0,0,0,-10,-10,-10,-10], 'max':[1,1,1,1,10,10,10,10]}
        result = prepare_state(state, stats, torch.device('cpu'))
        torch.testing.assert_close(result[:, :4], state[:, :4])
        torch.testing.assert_close(result[0, 4:], torch.tensor([1.,-1.,0.,0.5]))

    def test_nonfinite_state_is_rejected(self):
        stats = {'min':[0]*8, 'max':[1]*8}
        with self.assertRaisesRegex(ValueError, 'finite'):
            prepare_state(np.full((4,8),np.nan), stats, torch.device('cpu'))

    def test_relative_pose_accumulation(self):
        # Two 1m increments with an 8-degree heading change after the first.
        normalized = torch.tensor([[-0.75,0,1],[-0.75,0,0.]])
        result = decode_trajectory(normalized)
        angle = torch.tensor(torch.pi/180*8)
        expected = torch.tensor([[1.,0.,angle],[1+torch.cos(angle),torch.sin(angle),angle]])
        torch.testing.assert_close(result, expected)


class AssetTests(unittest.TestCase):
    def test_model_load_casts_nonpersistent_buffers(self):
        model = torch.nn.Module()
        model.register_parameter('weight', torch.nn.Parameter(torch.zeros(1, dtype=torch.bfloat16)))
        model.register_buffer('rope_frequency', torch.ones(2, dtype=torch.float32), persistent=False)
        model.config = SimpleNamespace(action_dim=3, state_dim=8)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'norm_stats_autodrive_2hz_8action.json').write_text(json.dumps({'norm_stats':{'observation.state':{'min':[0]*8,'max':[1]*8}}}))
            torch.save(torch.zeros(2,4096), root/'autodrive_t5_embedding.pt')
            with patch('svwam.planner.AutoencoderKLWan.from_pretrained', return_value=torch.nn.Module()):
                with patch('svwam.planner.CasualWorldActionTransformer.from_pretrained', return_value=(model, {})):
                    planner = SVWAMPlanner.from_pretrained(root, device='cpu')
        self.assertEqual(planner.sampler.transformer.rope_frequency.dtype, torch.bfloat16)
        self.assertEqual(tuple(planner.prompt.shape), (1,64,4096))

    def test_local_assets_do_not_contact_hub(self):
        with tempfile.TemporaryDirectory() as root:
            with patch('svwam.planner.snapshot_download') as download:
                self.assertEqual(resolve_checkpoint(root), Path(root))
                download.assert_not_called()

    def test_missing_absolute_assets_fail(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError): resolve_checkpoint(Path(root)/'missing')

    def test_hub_download_is_limited_to_inference_assets(self):
        with patch('svwam.planner.snapshot_download', return_value='/cache/svwam') as download:
            self.assertEqual(resolve_checkpoint('owner/model'), Path('/cache/svwam'))
            patterns = download.call_args.kwargs['allow_patterns']
            self.assertIn('transformer/*', patterns)
            self.assertNotIn('*', patterns)


class CLITests(unittest.TestCase):
    def test_json_output_has_units_times_and_poses(self):
        from svwam.cli import main
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arrays = {key: np.zeros((4,8,8,3),dtype=np.uint8) for key in VIEW_KEYS}
            np.savez(root/'input.npz',ego_state=np.zeros((4,8),dtype=np.float32),**arrays)
            predicted = np.arange(36,dtype=np.float32).reshape(12,3)
            with patch('svwam.cli.SVWAMPlanner.from_pretrained') as load:
                load.return_value.predict.return_value = predicted
                with patch('sys.argv',['svwam-infer','--checkpoint','local','--input',str(root/'input.npz'),'--output',str(root/'trajectory.json')]):
                    main()
            result = json.loads((root/'trajectory.json').read_text())
            self.assertEqual(result['poses'],predicted.tolist())
            self.assertEqual(result['units'],['m','m','rad'])
            self.assertEqual(result['time_seconds'],[0.5*(i+1) for i in range(12)])


if __name__ == '__main__':
    unittest.main()

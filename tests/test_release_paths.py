"""Regression tests for local/Hugging Face model resolution without downloads."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from svwam.trainer.wa_casual_trainer import get_model_path
from svwam_engine import load_config
from svwam_data.datasets.openscene_dataset import OpenSceneDataset


class ModelPathTests(unittest.TestCase):
    def test_optional_and_existing_local_model_do_not_download(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('svwam.trainer.wa_casual_trainer.snapshot_download') as download:
                self.assertIsNone(get_model_path(None))
                self.assertEqual(get_model_path(directory), directory)
                download.assert_not_called()

    def test_missing_absolute_model_fails_before_hub_access(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch('svwam.trainer.wa_casual_trainer.snapshot_download') as download:
                with self.assertRaises(ValueError):
                    get_model_path(str(Path(directory) / 'missing'))
                download.assert_not_called()

    def test_hub_id_uses_supported_huggingface_api(self):
        with patch('svwam.trainer.wa_casual_trainer.snapshot_download', return_value='/cache/model') as download:
            self.assertEqual(get_model_path('example/model'), '/cache/model')
            download.assert_called_once_with(repo_id='example/model')


class ConfigAndIndexTests(unittest.TestCase):
    def test_default_train_entry_reaches_runner_without_launching_training(self):
        from scripts.train import main
        with patch('sys.argv', ['train.py']):
            with patch('svwam_engine.distributed.launch.run_tasks') as run:
                with patch('torch.cuda.set_device'):
                    main()
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0].models.action_dim, 3)

    def test_documented_python_training_module_and_attribute_load(self):
        name = 'svwam.configs.autodrive_6view_train_448x224_2hz_softdac_action12'
        config = load_config(name)
        self.assertEqual(config.models.action_dim, 3)
        self.assertEqual(config.models.clean_prefix_frames, 4)
        self.assertEqual(config.dataloaders.train.data_or_config[0].future_offsets, list(range(1, 13)))
        self.assertEqual(config, load_config(name + '.config'))

    def test_json_config_path_still_loads(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'
            path.write_text('{"name": "json"}')
            self.assertEqual(load_config(str(path)).name, 'json')

    def test_dataset_index_at_log_boundary(self):
        dataset = OpenSceneDataset(load_images=False)
        dataset._valid_lengths = [4, 5]
        dataset._cumulative_lengths = [4, 9]
        self.assertEqual(dataset._resolve_index(0), (0, 0))
        self.assertEqual(dataset._resolve_index(3), (0, 3))
        self.assertEqual(dataset._resolve_index(4), (1, 0))
        self.assertEqual(dataset._resolve_index(8), (1, 4))
        with self.assertRaises(IndexError): dataset._resolve_index(9)


if __name__ == '__main__': unittest.main()

import json
import pathlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import tyro
from svwam_data import load_dataset
from torch.utils.data import DataLoader
from torch.utils.data.dataset import Dataset
from tqdm import tqdm


@dataclass
class NormStats:
    mean: np.ndarray
    std: np.ndarray
    min: np.ndarray
    max: np.ndarray
    q01: np.ndarray | None = None  # 1st quantile
    q99: np.ndarray | None = None  # 99th quantile

    def to_dict(self) -> dict[str, Any]:
        def _to_list(x: np.ndarray | None) -> list[float] | None:
            if x is None:
                return None
            return np.asarray(x).tolist()

        return {
            "mean": _to_list(self.mean),
            "std": _to_list(self.std),
            "min": _to_list(self.min),
            "max": _to_list(self.max),
            "q01": _to_list(self.q01),
            "q99": _to_list(self.q99),
        }


class RunningStats:
    """Compute running statistics of a batch of vectors."""

    def __init__(self):
        self._count = 0
        self._mean = None
        self._mean_of_squares = None
        self._min = None
        self._max = None
        self._histograms = None
        self._bin_edges = None
        self._num_quantile_bins = 5000  # for computing quantiles on the fly

    def update(self, batch: np.ndarray) -> None:
        """Update the running statistics with a batch of vectors.

        Args:
            batch (np.ndarray): A 2D array where each row is a new vector.
        """
        if batch.ndim == 1:
            batch = batch.reshape(-1, 1)
        num_elements, vector_length = batch.shape
        if self._count == 0:
            self._mean = np.mean(batch, axis=0)
            self._mean_of_squares = np.mean(batch**2, axis=0)
            self._min = np.min(batch, axis=0)
            self._max = np.max(batch, axis=0)
            self._histograms = [np.zeros(self._num_quantile_bins) for _ in range(vector_length)]
            self._bin_edges = [np.linspace(self._min[i] - 1e-10, self._max[i] + 1e-10, self._num_quantile_bins + 1) for i in range(vector_length)]
        else:
            if vector_length != self._mean.size:
                raise ValueError('The length of new vectors does not match the initialized vector length.')
            new_max = np.max(batch, axis=0)
            new_min = np.min(batch, axis=0)
            max_changed = np.any(new_max > self._max)
            min_changed = np.any(new_min < self._min)
            self._max = np.maximum(self._max, new_max)
            self._min = np.minimum(self._min, new_min)

            if max_changed or min_changed:
                self._adjust_histograms()

        self._count += num_elements

        batch_mean = np.mean(batch, axis=0)
        batch_mean_of_squares = np.mean(batch**2, axis=0)

        # Update running mean and mean of squares.
        self._mean += (batch_mean - self._mean) * (num_elements / self._count)
        self._mean_of_squares += (batch_mean_of_squares - self._mean_of_squares) * (num_elements / self._count)

        self._update_histograms(batch)

    def get_statistics(self) -> NormStats:
        """Compute and return the statistics of the vectors processed so far.

        Returns:
            dict: A dictionary containing the computed statistics.
        """
        if self._count < 2:
            raise ValueError('Cannot compute statistics for less than 2 vectors.')

        variance = self._mean_of_squares - self._mean**2
        stddev = np.sqrt(np.maximum(0, variance))
        q01, q99 = self._compute_quantiles([0.01, 0.99])
        return NormStats(mean=self._mean, std=stddev, min=self._min, max=self._max, q01=q01, q99=q99)

    def _adjust_histograms(self):
        """Adjust histograms when min or max changes."""
        for i in range(len(self._histograms)):
            old_edges = self._bin_edges[i]
            new_edges = np.linspace(self._min[i], self._max[i], self._num_quantile_bins + 1)

            # Redistribute the existing histogram counts to the new bins
            new_hist, _ = np.histogram(old_edges[:-1], bins=new_edges, weights=self._histograms[i])

            self._histograms[i] = new_hist
            self._bin_edges[i] = new_edges

    def _update_histograms(self, batch: np.ndarray) -> None:
        """Update histograms with new vectors."""
        for i in range(batch.shape[1]):
            hist, _ = np.histogram(batch[:, i], bins=self._bin_edges[i])
            self._histograms[i] += hist

    def _compute_quantiles(self, quantiles):
        """Compute quantiles based on histograms."""
        results = []
        for q in quantiles:
            target_count = q * self._count
            q_values = []
            for hist, edges in zip(self._histograms, self._bin_edges, strict=True):
                cumsum = np.cumsum(hist)
                idx = np.searchsorted(cumsum, target_count)
                q_values.append(edges[idx])
            results.append(np.array(q_values))
        return results


class TransformDataset(Dataset):
    def __init__(self, dataset, data_transforms, return_keys):
        self.dataset = dataset
        self.data_transforms = data_transforms
        self.return_keys = return_keys

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data = self.dataset[idx]
        for transform in self.data_transforms:
            data = transform(data)

        result = {}
        for key in self.return_keys:
            values = np.asarray(data[key], dtype=np.float64)
            result[key] = values.reshape(-1, values.shape[-1])
        return result


def serialize_json(norm_stats: dict[str, NormStats], meta: dict[str, Any] | None = None) -> str:
    """Serialize the running statistics to a JSON string."""
    payload = {
        "norm_stats": {
            key: value.to_dict()
            for key, value in norm_stats.items()
        }
    }
    if meta is not None:
        payload["meta"] = meta
    return json.dumps(payload, indent=2)


class SetEmbodimentId:
    """Attach a constant embodiment id to each sample."""

    def __init__(self, embodiment_id: int):
        self.embodiment_id = int(embodiment_id)

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        embodiment_id = self.embodiment_id
        data['embodiment_id'] = embodiment_id
        return data


class RenameKey:
    """Rename a data key in-place when the source key exists."""

    def __init__(self, source_key: str, target_key: str):
        self.source_key = str(source_key)
        self.target_key = str(target_key)

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        if self.source_key == self.target_key:
            return data
        if self.source_key not in data:
            raise KeyError(f"Missing key to rename: {self.source_key}")
        data[self.target_key] = data.pop(self.source_key)
        return data


class PadStateAndActionDims:
    """Zero-pad state and action tensors to independent target dimensions."""

    def __init__(self, state_dim: int, action_dim: int, action_key: str = 'action'):
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.action_key = str(action_key)

    def _pad_to_dim(self, x, target_dim: int):
        x = np.asarray(x)
        current_dim = x.shape[-1]
        if current_dim >= target_dim:
            return x[..., :target_dim]
        out_shape = list(x.shape)
        out_shape[-1] = target_dim
        out = np.zeros(out_shape, dtype=x.dtype)
        out[..., :current_dim] = x
        return out

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        data['observation.state'] = self._pad_to_dim(data['observation.state'], self.state_dim)
        if self.action_key in data:
            data[self.action_key] = self._pad_to_dim(data[self.action_key], self.action_dim)
        return data


class SelectActionFrames:
    """Select sparse action frames from a denser action sequence."""

    def __init__(self, frame_offsets: list[int], action_key: str = 'action'):
        self.frame_offsets = [int(i) for i in frame_offsets]
        self.action_key = str(action_key)

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        if self.action_key not in data:
            return data
        action = np.asarray(data[self.action_key])
        selected = np.zeros((len(self.frame_offsets), action.shape[-1]), dtype=action.dtype)
        for pos, src_idx in enumerate(self.frame_offsets):
            if 0 <= src_idx < action.shape[0]:
                selected[pos] = action[src_idx]
        data[self.action_key] = selected
        return data


def compute_norm_stats(
    data_paths: list[str],
    output_path: str | pathlib.Path,
    embodiment_id: int,
    delta_mask: list[bool],
    dataset_class: str = 'LeRobotDataset',
    split: str | None = None,
    sample_rate: float = 1.0,
    action_chunk: int = 50,
    action_dim: int = 32,
    state_dim: int | None = None,
    action_frame_offsets: list[int] | None = None,
    action_key: str = 'action',
    use_action_delta: bool = True,
    exclude_tail_frames: int = 0,
    future_offsets: list[int] | None = None,
    camera_mapping_json: str | None = None,
    log_names_path: str | None = None,
    max_logs: int = 0,
    num_workers: int = 64,
) -> None:
    """Compute normalization statistics and write them to JSON.

    This function loads dataset(s), applies transforms (embodiment id assignment,
    delta action repacking, and padding), accumulates running statistics for
    states and actions, and writes the results to ``output_path``.

    Args:
        data_paths: List of dataset paths to process.
        output_path: Destination file path for the computed norm stats JSON.
        embodiment_id: Embodiment id used as the key for the delta mask mapping.
        delta_mask: Per-dimension mask (1=delta, 0=absolute)
        dataset_class: Dataset class name understood by ``svwam_data.load_dataset``.
        split: Optional raw OpenScene split name such as ``trainval``.
        sample_rate: Fraction of samples to process, in the range [0, 1].
        action_chunk: Temporal window size used when computing action deltas.
        action_dim: Expected action dimensionality used for padding.
        state_dim: Expected state dimensionality used for padding. Defaults to ``action_dim``.
        action_frame_offsets: Optional sparse frame indices used to subsample the raw action sequence.
        action_key: Dataset field name containing the action tensor/trajectory.
        use_action_delta: Whether to query/convert a denser action rollout like the robot baseline.
        exclude_tail_frames: Drop the last N frames of each episode from sampling.
        future_offsets: Optional future offsets for raw OpenScene future pose sampling.
        camera_mapping_json: Optional raw OpenScene camera mapping JSON/path.
        log_names_path: Optional txt file containing raw OpenScene log names to keep.
        max_logs: Limit the number of raw OpenScene logs scanned when non-zero.
        num_workers: Number of PyTorch DataLoader worker processes to use.
    """
    if state_dim is None:
        state_dim = action_dim

    delta_masks: dict[int, list[int] | None] = {embodiment_id: delta_mask}
    data_or_config = []
    for data_path in data_paths:
        dataset_cfg = dict(
            _class_name=dataset_class,
            data_path=data_path,
            exclude_tail_frames=exclude_tail_frames,
        )
        if dataset_class == 'LeRobotDataset':
            dataset_cfg["skip_video_decoding"] = True
            if use_action_delta and action_key == 'action':
                dataset_cfg["delta_info"] = dict(
                    action=max(action_chunk, (max(action_frame_offsets) + 1) if action_frame_offsets else action_chunk),
                )
        elif dataset_class == 'OpenSceneDataset':
            dataset_cfg["split"] = split
            dataset_cfg["load_images"] = False
            dataset_cfg["max_logs"] = int(max_logs)
            dataset_cfg["log_names_path"] = log_names_path
            if future_offsets is not None:
                dataset_cfg["future_offsets"] = [int(i) for i in future_offsets]
            if camera_mapping_json is not None:
                dataset_cfg["camera_mapping_json"] = camera_mapping_json
        data_or_config.append(dataset_cfg)
    dataset = load_dataset(data_or_config)

    data_transforms = [
        SetEmbodimentId(embodiment_id=embodiment_id),
    ]
    canonical_action_key = 'action'
    if action_key != canonical_action_key:
        data_transforms.append(RenameKey(source_key=action_key, target_key=canonical_action_key))
    if action_frame_offsets is not None:
        data_transforms.append(SelectActionFrames(frame_offsets=action_frame_offsets, action_key=canonical_action_key))
    if use_action_delta:
        from svwam_nn.action_transforms import DeltaActions

        data_transforms.append(DeltaActions(mask=delta_masks))
    data_transforms.append(
        PadStateAndActionDims(state_dim=state_dim, action_dim=action_dim, action_key=canonical_action_key)
    )

    keys = ['observation.state', canonical_action_key]
    stats = {key: RunningStats() for key in keys}

    dataset_size = len(dataset)
    num_frames = int(sample_rate * dataset_size)

    transform_dataset = TransformDataset(dataset, data_transforms, keys)
    dataloader = DataLoader(
        transform_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=True,
    )

    for batch_idx, batch_data in tqdm(enumerate(dataloader), total=num_frames):
        if batch_idx >= num_frames:
            break
        for key in keys:
            stats[key].update(batch_data[key][0].numpy())

    norm_stats = {key: stats.get_statistics() for key, stats in stats.items()}
    meta = {
        "dataset_class": dataset_class,
        "dataset_size": dataset_size,
        "sample_rate": float(sample_rate),
        "sample_count": num_frames,
        "data_paths": [str(path) for path in data_paths],
        "split": split,
        "action_key": action_key,
        "action_dim": int(action_dim),
        "state_dim": int(state_dim),
    }

    print(f'Writing stats to: {output_path}')
    output_path = pathlib.Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(serialize_json(norm_stats, meta=meta))


if __name__ == '__main__':
    tyro.cli(compute_norm_stats)

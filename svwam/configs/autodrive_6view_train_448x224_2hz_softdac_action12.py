from .base_6view import config as base_config
import os


def _clone(value):
    if isinstance(value, dict):
        return {k: _clone(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone(v) for v in value]
    return value


config = _clone(base_config)

project_dir = os.environ.get(
    "SVWAM_OUTPUT_DIR",
    "outputs/svwam_train",
)
history_frames = 4
future_action_chunk = 12
image_frame_offsets = list(range(-(history_frames - 1), future_action_chunk + 1))
transformer_pretrained = os.environ.get("SVWAM_TRANSFORMER_PATH")

config["project_dir"] = project_dir
config["models"]["view_dir"] = project_dir
config["models"]["transformer_pretrained"] = transformer_pretrained

train_data = config["dataloaders"]["train"]["data_or_config"][0]
train_data["history_num_frames"] = history_frames
train_data["future_offsets"] = list(range(1, future_action_chunk + 1))
train_data["exclude_tail_frames"] = future_action_chunk
train_data["image_frame_offsets"] = image_frame_offsets
# Use a dedicated cache because the action horizon differs from the base config.
train_data["index_cache_path"] = os.environ.get(
    "OPENSCENE_TRAIN_INDEX_CACHE",
    "outputs/cache/openscene_trainval_action12.json",
)

config["dataloaders"]["train"]["batch_size_per_gpu"] = 4
config["dataloaders"]["train"]["num_workers"] = 4
config["dataloaders"]["train"]["transform"]["num_frames"] = future_action_chunk
config["dataloaders"]["train"]["transform"]["action_key"] = "future_action"
config["dataloaders"]["train"]["transform"]["soft_dac_map_radius"] = 90.0
config["dataloaders"]["train"]["transform"]["soft_dac_x_bounds"] = (-20.0, 80.0)
config["dataloaders"]["train"]["transform"]["soft_dac_y_bounds"] = (-40.0, 40.0)

config["models"]["clean_prefix_frames"] = history_frames
config["models"]["history_action_tokens"] = 0
config["models"]["prefix_visible_future_values"] = []
config["models"]["prefix_visible_future_probs"] = []
config["models"]["soft_dac_loss_weight"] = 0.1
config["models"]["soft_dac_simulator"] = "official_lqr"
config["models"]["soft_dac_num_sim_poses"] = 60
config["models"]["soft_dac_sim_interval"] = 0.1
config["models"]["soft_dac_action_interval"] = 0.5
config["models"]["soft_dac_tracking_horizon"] = 10
config["models"]["soft_dac_aggregation"] = "logmeanexp"
config["models"]["soft_dac_agg_temperature"] = 0.1
config["models"]["sim_alignment_loss_weight"] = 0.05
config["models"]["sim_alignment_smooth_l1_beta"] = 0.1
# 60 simulated poses are at 0.1s; every 5th pose recovers the 0.5s action-token rate.
config["models"]["sim_alignment_downsample_stride"] = 5
config["models"]["visual_loss_weight"] = 1.0
config["models"]["action_diffusion_weight"] = 1.0

config["train"]["resume"] = True
config["train"]["gradient_accumulation_steps"] = 5
config["train"]["checkpoint_interval"] = 500
config["train"]["checkpoint_total_limit"] = 20

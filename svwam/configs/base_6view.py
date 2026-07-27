import os


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(name, default)


history_frames = 4
future_action_chunk = 8
action_dim = 3
state_dim = 8
video_fps = 2
dst_size = (448, 224)
resize_first_size = (455, 256)

project_dir = _env("SVWAM_OUTPUT_DIR", "outputs/svwam_train")
data_dir = _env("OPENSCENE_ROOT")
split = _env("OPENSCENE_SPLIT", "trainval")
norm_stats_path = _env("SVWAM_STATS_PATH")
default_t5_embedding_path = _env("SVWAM_T5_EMBEDDING_PATH")
wan_model_id = _env("WAN_MODEL_ID")
transformer_pretrained = _env("SVWAM_TRANSFORMER_PATH")
nuplan_maps_root = _env("NUPLAN_MAPS_ROOT")
index_cache_path = _env("OPENSCENE_TRAIN_INDEX_CACHE", "outputs/cache/openscene_trainval_index.json")

view_keys = [
    "observation.images.cam_left_front",
    "observation.images.cam_front",
    "observation.images.cam_right_front",
    "observation.images.cam_right_rear",
    "observation.images.cam_rear",
    "observation.images.cam_left_rear",
]
image_frame_offsets = list(range(-(history_frames - 1), future_action_chunk + 1))

config = dict(
    project_dir=project_dir,
    runners=["svwam.trainer.wa_casual_trainer.CasualWATrainer"],
    launch=dict(
        gpu_ids=[0],
        distributed_type="DEEPSPEED",
        deepspeed_config=dict(
            deepspeed_config_file="accelerate_configs/zero2.json",
        ),
        until_completion=True,
    ),
    dataloaders=dict(
        train=dict(
            data_or_config=[
                dict(
                    _class_name="OpenSceneDataset",
                    data_path=data_dir,
                    split=split,
                    exclude_tail_frames=future_action_chunk,
                    history_num_frames=history_frames,
                    future_offsets=list(range(1, future_action_chunk + 1)),
                    future_action_mode="step",
                    image_frame_offsets=image_frame_offsets,
                    index_cache_path=index_cache_path,
                    load_images=True,
                )
            ],
            batch_size_per_gpu=4,
            num_workers=4,
            transform=dict(
                type="WATransformsLerobot",
                robotype_to_embed_id={"autodrive": 0},
                dst_size=dst_size,
                resize_first_size=resize_first_size,
                fps=video_fps,
                num_frames=future_action_chunk,
                is_train=True,
                norm_path=[norm_stats_path],
                model_action_dim=action_dim,
                model_state_dim=state_dim,
                action_key="future_action",
                norm_mode="epona_relative",
                state_norm_mode="minmax",
                action_delta_mask=[False, False, False],
                num_views=len(view_keys),
                view_keys=view_keys,
                t5_len=64,
                default_t5_embedding_path=default_t5_embedding_path,
                compute_soft_dac_field=True,
                nuplan_maps_root=nuplan_maps_root,
                nuplan_map_version="nuplan-maps-v1.0",
                soft_dac_map_radius=60.0,
                soft_dac_resolution=0.5,
                soft_dac_x_bounds=(-20.0, 80.0),
                soft_dac_y_bounds=(-40.0, 40.0),
                image_cfg=dict(
                    mask_generator=dict(
                        max_ref_frames=1,
                        start=1,
                        factor=1,
                    ),
                ),
            ),
            sampler=dict(type="DefaultSampler"),
            collator=dict(is_equal=True),
        ),
        test=dict(),
    ),
    models=dict(
        pretrained=wan_model_id,
        vae_pretrained=os.path.join(wan_model_id, "vae") if wan_model_id else None,
        transformer_pretrained=transformer_pretrained,
        strict=False,
        action_dim=action_dim,
        state_dim=state_dim,
        flow_shift=5.0,
        expand_timesteps=True,
        view_dir=project_dir,
        state_repeats=1,
        video_fps=video_fps,
        norm_stats_path=norm_stats_path,
        action_norm_mode="epona_relative",
        clean_prefix_frames=history_frames,
        history_action_tokens=0,
        prefix_visible_future_values=[],
        prefix_visible_future_probs=[],
        front_view_index=1,
        num_views=len(view_keys),
        use_4frame_reference_vae_alignment=True,
        visualize_front_trajectory=True,
        visual_decode_size=(dst_size[0] * len(view_keys), dst_size[1]),
        visualize_input_video=True,
        visualize_pred_video=True,
        visual_loss_weight=1.0,
        action_diffusion_weight=1.0,
        action_recon_weight=0.0,
        action_cumulative_weight=0.0,
        action_endpoint_weight=0.0,
        future_only_action_loss=True,
        future_action_loss_max_weight=1.0,
        future_action_loss_power=1.0,
        soft_dac_loss_weight=0.1,
        soft_dac_safe_margin=0.2,
        soft_dac_temperature=0.2,
        soft_dac_oob_distance=5.0,
        soft_dac_simulator="official_lqr",
        soft_dac_num_sim_poses=40,
        soft_dac_sim_interval=0.1,
        soft_dac_action_interval=0.5,
        soft_dac_tracking_horizon=10,
        soft_dac_aggregation="logmeanexp",
        soft_dac_agg_temperature=0.1,
        sim_alignment_loss_weight=0.05,
        sim_alignment_smooth_l1_beta=0.1,
        sim_alignment_downsample_stride=5,
    ),
    optimizers=dict(
        type="AdamW",
        lr=5e-5,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=1e-2,
    ),
    schedulers=dict(
        type="WarmupCosineScheduler",
        warmup_steps=1000,
        decay_steps=100000,
        end_value=0.02,
    ),
    train=dict(
        resume=False,
        max_epochs=0,
        max_steps=100000,
        gradient_accumulation_steps=5,
        mixed_precision="bf16",
        checkpoint_interval=500,
        checkpoint_total_limit=20,
        checkpoint_safe_serialization=True,
        checkpoint_strict=False,
        log_with="tensorboard",
        log_interval=1,
        with_ema=True,
        activation_checkpointing=False,
        activation_class_names=["WanAttention"],
    ),
    test=dict(),
)

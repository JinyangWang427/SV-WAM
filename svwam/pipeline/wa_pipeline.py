import copy
import html
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import PIL
import regex as re
import torch
from diffusers.callbacks import MultiPipelineCallbacks, PipelineCallback
from diffusers.image_processor import PipelineImageInput
from diffusers.loaders import WanLoraLoaderMixin
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from diffusers.utils import is_ftfy_available, is_torch_xla_available, logging
from diffusers.utils.torch_utils import randn_tensor
from diffusers.video_processor import VideoProcessor
from transformers import AutoTokenizer, CLIPImageProcessor, CLIPVisionModel, UMT5EncoderModel

from diffusers.models import AutoencoderKLWan


if is_torch_xla_available():
    import torch_xla.core.xla_model as xm

    _XLA_AVAILABLE = True
else:
    _XLA_AVAILABLE = False

logger = logging.get_logger(__name__)

if is_ftfy_available():
    import ftfy


def _basic_clean(text: str) -> str:
    text = ftfy.fix_text(text)
    text = html.unescape(html.unescape(text))
    return text.strip()


def _whitespace_clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _prompt_clean(text: str) -> str:
    return _whitespace_clean(_basic_clean(text))


def retrieve_latents(encoder_output: torch.Tensor, generator: Optional[torch.Generator] = None, sample_mode: str = "sample"):
    if hasattr(encoder_output, "latent_dist") and sample_mode == "sample":
        return encoder_output.latent_dist.sample(generator)
    if hasattr(encoder_output, "latent_dist") and sample_mode == "argmax":
        return encoder_output.latent_dist.mode()
    if hasattr(encoder_output, "latents"):
        return encoder_output.latents
    raise AttributeError("Could not access latents of provided encoder_output")


def _downsample_first_frame_mask(first_frame_mask: torch.Tensor, patch_h: int, patch_w: int) -> torch.Tensor:
    token_h = int(first_frame_mask.shape[-2]) // int(patch_h)
    token_w = int(first_frame_mask.shape[-1]) // int(patch_w)
    cropped = first_frame_mask[..., : token_h * patch_h, : token_w * patch_w]
    return cropped[..., ::patch_h, ::patch_w]


def _get_frame_per_tokens(first_frame_mask: torch.Tensor, patch_h: int, patch_w: int) -> int:
    token_h = int(first_frame_mask.shape[-2]) // int(patch_h)
    token_w = int(first_frame_mask.shape[-1]) // int(patch_w)
    return token_h * token_w


def _module_dtype(module: torch.nn.Module, fallback: torch.dtype) -> torch.dtype:
    try:
        return next(module.parameters()).dtype
    except StopIteration:
        return fallback


class WAPipeline(DiffusionPipeline, WanLoraLoaderMixin):
    model_cpu_offload_seq = "text_encoder->image_encoder->transformer->transformer_2->vae"
    _callback_tensor_inputs = ["latents", "prompt_embeds", "negative_prompt_embeds"]
    _optional_components = ["transformer", "transformer_2", "image_encoder", "image_processor"]

    def __init__(
        self,
        tokenizer: AutoTokenizer,
        text_encoder: UMT5EncoderModel,
        vae: AutoencoderKLWan,
        scheduler: FlowMatchEulerDiscreteScheduler,
        image_processor: CLIPImageProcessor = None,
        image_encoder: CLIPVisionModel = None,
        transformer=None,
        transformer_2=None,
        boundary_ratio: Optional[float] = None,
        expand_timesteps: bool = False,
        prepend_first_history_frame_for_vae: int = 0,
        drop_initial_latent_frames: int = 0,
    ):
        super().__init__()

        self.register_modules(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            image_encoder=image_encoder,
            transformer=transformer,
            scheduler=scheduler,
            image_processor=image_processor,
            transformer_2=transformer_2,
        )
        self.register_to_config(
            boundary_ratio=boundary_ratio,
            expand_timesteps=expand_timesteps,
            prepend_first_history_frame_for_vae=int(prepend_first_history_frame_for_vae),
            drop_initial_latent_frames=int(drop_initial_latent_frames),
        )

        self.vae_scale_factor_temporal = self.vae.config.scale_factor_temporal if getattr(self, "vae", None) else 4
        self.vae_scale_factor_spatial = self.vae.config.scale_factor_spatial if getattr(self, "vae", None) else 8
        self.video_processor = VideoProcessor(vae_scale_factor=self.vae_scale_factor_spatial)
        self.image_processor = image_processor
        self.action_scheduler = copy.deepcopy(scheduler)

    def _use_geometry_latent(self) -> bool:
        return False

    def _video_latent_width(self, width: int) -> int:
        return int(width) // self.vae_scale_factor_spatial

    def _joint_latent_width(self, width: int) -> int:
        base_width = self._video_latent_width(width)
        return base_width * (2 if self._use_geometry_latent() else 1)

    def _get_effective_vae_num_frames(self, num_frames: int) -> int:
        """Convert semantic timeline length to the actual VAE input length."""
        num_frames = max(int(num_frames), 1)
        prepend_frames = max(0, int(self.config.prepend_first_history_frame_for_vae))
        return num_frames + prepend_frames

    def _get_t5_prompt_embeds(
        self,
        prompt: Union[str, List[str]] = None,
        num_videos_per_prompt: int = 1,
        max_sequence_length: int = 512,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        device = device or self._execution_device
        dtype = dtype or self.text_encoder.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt
        prompt = [_prompt_clean(u) for u in prompt]
        batch_size = len(prompt)

        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        text_input_ids, mask = text_inputs.input_ids, text_inputs.attention_mask
        seq_lens = mask.gt(0).sum(dim=1).long()

        prompt_embeds = self.text_encoder(text_input_ids.to(device), mask.to(device)).last_hidden_state
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)
        prompt_embeds = [u[:v] for u, v in zip(prompt_embeds, seq_lens)]
        prompt_embeds = torch.stack(
            [torch.cat([u, u.new_zeros(max_sequence_length - u.size(0), u.size(1))]) for u in prompt_embeds], dim=0
        )

        _, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_videos_per_prompt, seq_len, -1)

        return prompt_embeds

    def encode_image(self, image: PipelineImageInput, device: Optional[torch.device] = None):
        device = device or self._execution_device
        image = self.image_processor(images=image, return_tensors="pt").to(device)
        image_embeds = self.image_encoder(**image, output_hidden_states=True)
        return image_embeds.hidden_states[-2]

    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        negative_prompt: Optional[Union[str, List[str]]] = None,
        do_classifier_free_guidance: bool = True,
        num_videos_per_prompt: int = 1,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        max_sequence_length: int = 226,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        device = device or self._execution_device

        prompt = [prompt] if isinstance(prompt, str) else prompt
        if prompt is not None:
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        if prompt_embeds is None:
            prompt_embeds = self._get_t5_prompt_embeds(
                prompt=prompt,
                num_videos_per_prompt=num_videos_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )

        if do_classifier_free_guidance and negative_prompt_embeds is None:
            negative_prompt = negative_prompt or ""
            negative_prompt = batch_size * [negative_prompt] if isinstance(negative_prompt, str) else negative_prompt

            if prompt is not None and type(prompt) is not type(negative_prompt):
                raise TypeError(
                    f"`negative_prompt` should be the same type to `prompt`, but got {type(negative_prompt)} != {type(prompt)}."
                )
            if batch_size != len(negative_prompt):
                raise ValueError(
                    f"`negative_prompt`: {negative_prompt} has batch size {len(negative_prompt)}, but `prompt`: {prompt} has batch size {batch_size}."
                )

            negative_prompt_embeds = self._get_t5_prompt_embeds(
                prompt=negative_prompt,
                num_videos_per_prompt=num_videos_per_prompt,
                max_sequence_length=max_sequence_length,
                device=device,
                dtype=dtype,
            )

        return prompt_embeds, negative_prompt_embeds

    def check_inputs(
        self,
        prompt,
        negative_prompt,
        image,
        height,
        width,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        image_embeds=None,
        callback_on_step_end_tensor_inputs=None,
        guidance_scale_2=None,
    ):
        if image is not None and image_embeds is not None:
            raise ValueError(f"Cannot forward both `image`: {image} and `image_embeds`: {image_embeds}.")
        if image is None and image_embeds is None:
            raise ValueError("Provide either `image` or `prompt_embeds`.")
        if image is not None and not isinstance(image, torch.Tensor) and not isinstance(image, PIL.Image.Image):
            raise ValueError(f"`image` has to be of type `torch.Tensor` or `PIL.Image.Image` but is {type(image)}")
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(f"`height` and `width` have to be divisible by 16 but are {height} and {width}.")

        if callback_on_step_end_tensor_inputs is not None and not all(
            k in self._callback_tensor_inputs for k in callback_on_step_end_tensor_inputs
        ):
            raise ValueError(
                f"`callback_on_step_end_tensor_inputs` has to be in {self._callback_tensor_inputs}, but found {[k for k in callback_on_step_end_tensor_inputs if k not in self._callback_tensor_inputs]}"
            )

        if prompt is not None and prompt_embeds is not None:
            raise ValueError(f"Cannot forward both `prompt`: {prompt} and `prompt_embeds`: {prompt_embeds}.")
        if negative_prompt is not None and negative_prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `negative_prompt`: {negative_prompt} and `negative_prompt_embeds`: {negative_prompt_embeds}."
            )
        if prompt is None and prompt_embeds is None:
            raise ValueError("Provide either `prompt` or `prompt_embeds`.")
        if prompt is not None and (not isinstance(prompt, str) and not isinstance(prompt, list)):
            raise ValueError(f"`prompt` has to be of type `str` or `list` but is {type(prompt)}")
        if negative_prompt is not None and (not isinstance(negative_prompt, str) and not isinstance(negative_prompt, list)):
            raise ValueError(f"`negative_prompt` has to be of type `str` or `list` but is {type(negative_prompt)}")

        if self.config.boundary_ratio is None and guidance_scale_2 is not None:
            raise ValueError("`guidance_scale_2` is only supported when `boundary_ratio` is not None.")
        if self.config.boundary_ratio is not None and image_embeds is not None:
            raise ValueError("Cannot forward `image_embeds` when `boundary_ratio` is configured.")

    def prepare_latents(
        self,
        image: PipelineImageInput,
        batch_size: int,
        num_channels_latents: int = 16,
        height: int = 480,
        width: int = 832,
        num_frames: int = 81,
        dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        last_image: Optional[torch.Tensor] = None,
        action_chunk: Optional[int] = None,
        action_dim: Optional[int] = None,
        clean_prefix_frames: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if action_dim is None:
            action_dim = self._get_action_dim()
        video_latent_width = self._video_latent_width(width)

        if image.ndim == 4:
            image = image.unsqueeze(2)
        elif image.ndim != 5:
            raise ValueError(f"image tensor must be 4D or 5D, got {tuple(image.shape)}")

        if self.config.expand_timesteps:
            input_frames = int(image.shape[2])
            if input_frames >= num_frames:
                video_condition = image[:, :, :num_frames]
            else:
                pad_frames = num_frames - input_frames
                pad = image.new_zeros(image.shape[0], image.shape[1], pad_frames, height, width)
                video_condition = torch.cat([image, pad], dim=2)
        elif last_image is None:
            video_condition = torch.cat(
                [image, image.new_zeros(image.shape[0], image.shape[1], num_frames - 1, height, width)], dim=2
            )
        else:
            last_image = last_image.unsqueeze(2)
            video_condition = torch.cat(
                [image, image.new_zeros(image.shape[0], image.shape[1], num_frames - 2, height, width), last_image],
                dim=2,
            )
        video_condition = video_condition.to(device=device, dtype=self.vae.dtype)
        if int(self.config.prepend_first_history_frame_for_vae) > 0 and video_condition.shape[2] > 0:
            prefix = video_condition[:, :, :1].repeat(1, 1, int(self.config.prepend_first_history_frame_for_vae), 1, 1)
            video_condition = torch.cat([prefix, video_condition], dim=2)

        if isinstance(generator, list):
            latent_condition = [retrieve_latents(self.vae.encode(video_condition), sample_mode="argmax") for _ in generator]
            latent_condition = torch.cat(latent_condition)
        else:
            latent_condition = retrieve_latents(self.vae.encode(video_condition), sample_mode="argmax")
            latent_condition = latent_condition.repeat(batch_size, 1, 1, 1, 1)

        latent_condition = latent_condition.to(dtype)
        latents_mean = (
            torch.tensor(self.vae.config.latents_mean)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(device=latent_condition.device, dtype=latent_condition.dtype)
        )
        latents_std = 1.0 / (
            torch.tensor(self.vae.config.latents_std)
            .view(1, self.vae.config.z_dim, 1, 1, 1)
            .to(device=latent_condition.device, dtype=latent_condition.dtype)
        )
        latent_condition = (latent_condition - latents_mean) * latents_std
        prepend_latent_condition = None
        drop_initial_latent_frames = int(self.config.drop_initial_latent_frames)
        if drop_initial_latent_frames > 0 and latent_condition.shape[2] > drop_initial_latent_frames:
            # Keep the skipped L0 latent so final VAE decode restores the true 4n+1 timeline.
            prepend_latent_condition = latent_condition[:, :, :drop_initial_latent_frames].contiguous()
            latent_condition = latent_condition[:, :, drop_initial_latent_frames:].contiguous()
        shape = (
            batch_size,
            num_channels_latents,
            int(latent_condition.shape[2]),
            int(latent_condition.shape[3]),
            int(latent_condition.shape[4]),
        )
        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch size of {batch_size}."
            )

        if action_chunk is None:
            raise ValueError("action_chunk is required")
        action_shape = (batch_size, action_chunk, action_dim)
        action = randn_tensor(action_shape, generator=generator, device=device, dtype=dtype)

        if latents is None:
            latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        else:
            latents = latents.to(device=device, dtype=dtype)
            if tuple(latents.shape) != shape:
                raise ValueError(f"Provided latents shape {tuple(latents.shape)} does not match expected {shape}")

        if self.config.expand_timesteps:
            first_frame_mask = torch.ones(1, 1, shape[2], shape[3], shape[4], dtype=dtype, device=device)
            clean_prefix_frames = max(1, int(clean_prefix_frames))
            clean_prefix_latents = max(1, min(shape[2], int((clean_prefix_frames - 1) // self.vae_scale_factor_temporal + 1)))
            first_frame_mask[:, :, :clean_prefix_latents] = 0
            return latents, latent_condition, first_frame_mask, action, prepend_latent_condition

        latent_height = int(latent_condition.shape[3])
        latent_width = int(latent_condition.shape[4])
        mask_lat_size = torch.ones(batch_size, 1, num_frames, latent_height, latent_width)
        if last_image is None:
            mask_lat_size[:, :, list(range(1, num_frames))] = 0
        else:
            mask_lat_size[:, :, list(range(1, num_frames - 1))] = 0
        first_frame_mask = mask_lat_size[:, :, 0:1]
        first_frame_mask = torch.repeat_interleave(first_frame_mask, dim=2, repeats=self.vae_scale_factor_temporal)
        mask_lat_size = torch.concat([first_frame_mask, mask_lat_size[:, :, 1:, :]], dim=2)
        mask_lat_size = mask_lat_size.view(batch_size, -1, self.vae_scale_factor_temporal, latent_height, latent_width)
        mask_lat_size = mask_lat_size.transpose(1, 2)
        mask_lat_size = mask_lat_size.to(latent_condition.device)

        return latents, torch.concat([mask_lat_size, latent_condition], dim=1), prepend_latent_condition

    def _get_action_dim(self) -> int:
        transformer = self.transformer if self.transformer is not None else self.transformer_2
        if transformer is None:
            return 14
        action_dim = getattr(getattr(transformer, "config", None), "action_dim", None)
        if action_dim is not None:
            return int(action_dim)
        action_encoder = getattr(transformer, "action_encoder", None)
        if (
            isinstance(action_encoder, torch.nn.Sequential)
            and len(action_encoder) > 0
            and isinstance(action_encoder[0], torch.nn.Linear)
        ):
            return int(action_encoder[0].in_features)
        return 14

    @property
    def guidance_scale(self):
        return self._guidance_scale

    @property
    def do_classifier_free_guidance(self):
        return self._guidance_scale > 1

    @property
    def num_timesteps(self):
        return self._num_timesteps

    @property
    def current_timestep(self):
        return self._current_timestep

    @property
    def interrupt(self):
        return self._interrupt

    @property
    def attention_kwargs(self):
        return self._attention_kwargs

    @torch.no_grad()
    def __call__(
        self,
        image: PipelineImageInput,
        action_chunk: int,
        state: Optional[torch.Tensor] = None,
        prompt: Union[str, List[str]] = None,
        negative_prompt: Union[str, List[str]] = None,
        height: int = 480,
        width: int = 832,
        num_frames: int = 81,
        num_inference_steps: int = 50,
        guidance_scale: float = 5.0,
        guidance_scale_2: Optional[float] = None,
        num_videos_per_prompt: Optional[int] = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        image_embeds: Optional[torch.Tensor] = None,
        last_image: Optional[torch.Tensor] = None,
        output_type: Optional[str] = "np",
        action_only: bool = False,
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        callback_on_step_end: Optional[Union[Callable[[int, int, Dict], None], PipelineCallback, MultiPipelineCallbacks]] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        max_sequence_length: int = 512,
        forced_action: Optional[torch.Tensor] = None,
        force_action_every_step: bool = False,
        action_history: Optional[torch.Tensor] = None,
        history_action_tokens: int = 0,
        clean_prefix_frames: int = 1,
    ):
        if isinstance(callback_on_step_end, (PipelineCallback, MultiPipelineCallbacks)):
            callback_on_step_end_tensor_inputs = callback_on_step_end.tensor_inputs

        self.check_inputs(
            prompt,
            negative_prompt,
            image,
            height,
            width,
            prompt_embeds,
            negative_prompt_embeds,
            image_embeds,
            callback_on_step_end_tensor_inputs,
            guidance_scale_2,
        )

        num_frames = max(int(num_frames), 1)
        effective_vae_num_frames = self._get_effective_vae_num_frames(num_frames)
        if effective_vae_num_frames % self.vae_scale_factor_temporal != 1:
            logger.warning(
                "Effective VAE frame count `(num_frames + prepend - 1)` has to be divisible by %d. "
                "Rounding semantic `num_frames` from %d so the VAE sees a valid 4n+1 timeline.",
                self.vae_scale_factor_temporal,
                num_frames,
            )
            effective_vae_num_frames = (
                effective_vae_num_frames // self.vae_scale_factor_temporal * self.vae_scale_factor_temporal + 1
            )
            prepend_frames = max(0, int(self.config.prepend_first_history_frame_for_vae))
            num_frames = max(effective_vae_num_frames - prepend_frames, 1)

        if self.config.boundary_ratio is not None and guidance_scale_2 is None:
            guidance_scale_2 = guidance_scale

        self._guidance_scale = guidance_scale
        self._guidance_scale_2 = guidance_scale_2
        self._attention_kwargs = attention_kwargs
        self._current_timestep = None
        self._interrupt = False

        device = self._execution_device

        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        prompt_embeds, negative_prompt_embeds = self.encode_prompt(
            prompt=prompt,
            negative_prompt=negative_prompt,
            do_classifier_free_guidance=self.do_classifier_free_guidance,
            num_videos_per_prompt=num_videos_per_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            max_sequence_length=max_sequence_length,
            device=device,
        )

        transformer_dtype = self.transformer.dtype if self.transformer is not None else self.transformer_2.dtype
        prompt_embeds = prompt_embeds.to(transformer_dtype)
        if negative_prompt_embeds is not None:
            negative_prompt_embeds = negative_prompt_embeds.to(transformer_dtype)

        if self.transformer is not None and getattr(self.transformer.config, "image_dim", None) is not None:
            if image_embeds is None:
                if last_image is None:
                    image_embeds = self.encode_image(image, device)
                else:
                    image_embeds = self.encode_image([image, last_image], device)
            image_embeds = image_embeds.repeat(batch_size, 1, 1)
            image_embeds = image_embeds.to(transformer_dtype)

        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps
        self.action_scheduler.set_timesteps(num_inference_steps, device=device)
        action_timesteps = self.action_scheduler.timesteps
        if not torch.all(timesteps == action_timesteps):
            raise ValueError("timesteps and action_timesteps mismatch")

        num_channels_latents = self.vae.config.z_dim
        if isinstance(image, torch.Tensor) and image.ndim == 5:
            image = image.to(device=device, dtype=torch.float32)
        else:
            image = self.video_processor.preprocess(image, height=height, width=width).to(device, dtype=torch.float32)
            if image.ndim == 4 and clean_prefix_frames > 1:
                image = image.unsqueeze(2).repeat(1, 1, int(clean_prefix_frames), 1, 1)
        if last_image is not None:
            last_image = self.video_processor.preprocess(last_image, height=height, width=width).to(device, dtype=torch.float32)

        if state is None:
            raise ValueError("state is required")
        if state.ndim == 2:
            state = state.unsqueeze(0)
        elif state.ndim != 3:
            raise ValueError(f"state must be [T,D] or [B,T,D], got {tuple(state.shape)}")
        state = state.to(device=device, dtype=self.dtype)

        latents_outputs = self.prepare_latents(
            image,
            batch_size * num_videos_per_prompt,
            num_channels_latents,
            height,
            width,
            num_frames,
            torch.float32,
            device,
            generator,
            latents,
            last_image,
            action_chunk,
            clean_prefix_frames=clean_prefix_frames,
        )
        prepend_latent_condition = None
        if self.config.expand_timesteps:
            latents, condition, first_frame_mask, action, prepend_latent_condition = latents_outputs
        else:
            latents, condition, prepend_latent_condition = latents_outputs
            first_frame_mask = torch.ones(1, 1, latents.shape[2], latents.shape[3], latents.shape[4], device=device, dtype=latents.dtype)
            first_frame_mask[:, :, 0] = 0
            action = randn_tensor(
                (latents.shape[0], action_chunk, self._get_action_dim()),
                generator=generator,
                device=device,
                dtype=torch.float32,
            )
        clean_prefix_latents = int((first_frame_mask[0, 0, :, 0, 0] == 0).sum().item())

        action = action.to(dtype=transformer_dtype, device=device)
        history_action_fixed = None
        history_action_tokens = int(history_action_tokens)
        if action_history is not None:
            action_history = action_history.to(device=device, dtype=transformer_dtype)
            if action_history.ndim == 2:
                action_history = action_history.unsqueeze(0)
            if action_history.shape[0] == 1 and action.shape[0] > 1:
                action_history = action_history.expand(action.shape[0], -1, -1)
            if history_action_tokens <= 0:
                history_action_tokens = int(action_history.shape[1])
            history_action_tokens = min(history_action_tokens, int(action.shape[1]), int(action_history.shape[1]))
            action[:, :history_action_tokens] = action_history[:, :history_action_tokens]
            history_action_fixed = action[:, :history_action_tokens].clone()
        if forced_action is not None:
            forced_action = forced_action.to(device=device, dtype=transformer_dtype)
            if forced_action.ndim == 2:
                forced_action = forced_action.unsqueeze(0)
            if forced_action.shape[0] == 1 and action.shape[0] > 1:
                forced_action = forced_action.expand(action.shape[0], -1, -1)
            if forced_action.shape != action.shape:
                raise ValueError(f"forced_action shape {tuple(forced_action.shape)} must match action shape {tuple(action.shape)}")
            action = forced_action.clone()
        num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
        self._num_timesteps = len(timesteps)

        if self.config.boundary_ratio is not None:
            boundary_timestep = self.config.boundary_ratio * self.scheduler.config.num_train_timesteps
        else:
            boundary_timestep = None

        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                self._current_timestep = t

                if boundary_timestep is None or t >= boundary_timestep:
                    current_model = self.transformer
                    current_guidance_scale = guidance_scale
                else:
                    current_model = self.transformer_2
                    current_guidance_scale = guidance_scale_2

                patch_h, patch_w = current_model.config.patch_size[1:]
                if self.config.expand_timesteps:
                    latent_model_input = (1 - first_frame_mask) * condition + first_frame_mask * latents
                    latent_model_input = latent_model_input.to(transformer_dtype)
                    latent_token_mask = _downsample_first_frame_mask(first_frame_mask, patch_h, patch_w)
                    temp_ts = (latent_token_mask[0][0] * t).flatten()
                    timestep = temp_ts.unsqueeze(0).expand(latents.shape[0], -1)
                    noise_t = timestep[:, -2:-1]
                else:
                    ref_condition = condition[:, -num_channels_latents:, :1]
                    latent_model_input = ((1 - first_frame_mask) * ref_condition + first_frame_mask * latents).to(transformer_dtype)
                    timestep = t.expand(latents.shape[0])
                    noise_t = timestep[:, None]

                num_state_tokens = state.shape[1]
                num_action_tokens = action.shape[1]

                frame_per_tokens = _get_frame_per_tokens(first_frame_mask, patch_h, patch_w)
                latent_token_mask = _downsample_first_frame_mask(first_frame_mask, patch_h, patch_w)
                num_ref_tokens = clean_prefix_latents * frame_per_tokens
                video_timestep_tokens = (latent_token_mask[0, 0] * noise_t[0, 0]).flatten().unsqueeze(0)
                video_timestep_tokens = video_timestep_tokens.expand(latents.shape[0], -1)
                action_timestep = torch.zeros(
                    latents.shape[0],
                    num_action_tokens,
                    device=latent_model_input.device,
                    dtype=latent_model_input.dtype,
                )
                if history_action_tokens < num_action_tokens:
                    action_timestep[:, history_action_tokens:] = noise_t
                timestep_full = torch.cat(
                    [
                        torch.zeros(
                            latents.shape[0],
                            num_state_tokens,
                            device=latent_model_input.device,
                            dtype=latent_model_input.dtype,
                        ),
                        video_timestep_tokens[:, :num_ref_tokens],
                        action_timestep,
                        video_timestep_tokens[:, num_ref_tokens:],
                    ],
                    dim=1,
                )

                with current_model.cache_context("cond"):
                    model_out = current_model(
                        ref_latents=latent_model_input[:, :, :clean_prefix_latents],
                        noisy_latents=latent_model_input[:, :, clean_prefix_latents:],
                        timestep=timestep_full,
                        encoder_hidden_states=prompt_embeds,
                        return_dict=False,
                        action=action,
                        state=state,
                        action_only=action_only,
                        history_action_tokens=history_action_tokens,
                    )
                    if action_only:
                        noise_pred = None
                        action_pred = model_out
                    else:
                        noise_pred, action_pred = model_out

                if (not action_only) and self.do_classifier_free_guidance:
                    with current_model.cache_context("uncond"):
                        noise_uncond, _ = current_model(
                            ref_latents=latent_model_input[:, :, :clean_prefix_latents],
                            noisy_latents=latent_model_input[:, :, clean_prefix_latents:],
                            timestep=timestep_full,
                            encoder_hidden_states=negative_prompt_embeds,
                            encoder_hidden_states_image=image_embeds,
                            attention_kwargs=attention_kwargs,
                            return_dict=False,
                            action=action,
                            state=state,
                            history_action_tokens=history_action_tokens,
                        )
                        noise_pred = noise_uncond + current_guidance_scale * (noise_pred - noise_uncond)

                if not action_only:
                    latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
                if force_action_every_step and forced_action is not None:
                    action = forced_action.clone()
                else:
                    action = self.action_scheduler.step(action_pred, t, action, return_dict=False)[0]
                if history_action_fixed is not None and history_action_tokens > 0:
                    action[:, :history_action_tokens] = history_action_fixed

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)
                    negative_prompt_embeds = callback_outputs.pop("negative_prompt_embeds", negative_prompt_embeds)

                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()

                if _XLA_AVAILABLE:
                    xm.mark_step()

        imgs = None
        if not action_only:
            latents[:, :, :clean_prefix_latents] = latent_model_input[:, :, :clean_prefix_latents]
            decode_latents = latents
            latents_mean = (
                torch.tensor(self.vae.config.latents_mean)
                .view(1, self.vae.config.z_dim, 1, 1, 1)
                .to(latents.device, latents.dtype)
            )
            latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
                latents.device, latents.dtype
            )

            if prepend_latent_condition is not None and int(prepend_latent_condition.shape[2]) > 0:
                prepend_latent_condition = prepend_latent_condition.to(device=decode_latents.device, dtype=decode_latents.dtype)
                decode_latents = torch.cat([prepend_latent_condition, decode_latents], dim=2)
            decode_latents = decode_latents / latents_std + latents_mean
            imgs = self.vae.decode(decode_latents.bfloat16(), return_dict=False)[0]

        if not return_dict:
            return imgs, action

        return {"images": imgs, "action": action}

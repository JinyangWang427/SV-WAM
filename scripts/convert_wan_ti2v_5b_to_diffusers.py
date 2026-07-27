import argparse
import inspect
import json
import os
import shutil
from pathlib import Path
from typing import Dict, Tuple

import torch
from diffusers import WanTransformer3DModel
from diffusers.loaders.single_file_utils import convert_wan_transformer_to_diffusers
from diffusers.models import AutoencoderKLWan
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file


OFFICIAL_DIFFUSERS_REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
CONFIG_FILES = ("model_index.json", "transformer/config.json", "vae/config.json")


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


def download_official_configs(cache_dir: Path) -> Dict[str, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    downloaded = {}
    for filename in CONFIG_FILES:
        downloaded[filename] = Path(
            hf_hub_download(repo_id=OFFICIAL_DIFFUSERS_REPO, filename=filename, cache_dir=str(cache_dir))
        )
    return downloaded


def init_model_from_config(model_cls, config_path: Path):
    config = load_json(config_path)
    signature = inspect.signature(model_cls.__init__)
    valid_keys = {name for name in signature.parameters if name != "self"}
    kwargs = {key: value for key, value in config.items() if key in valid_keys}
    return model_cls(**kwargs)


def load_raw_transformer(raw_root: Path) -> Tuple[dict, dict]:
    index_path = raw_root / "diffusion_pytorch_model.safetensors.index.json"
    index_data = load_json(index_path)
    state_dict = {}
    for shard_name in sorted(set(index_data["weight_map"].values())):
        state_dict.update(load_file(str(raw_root / shard_name)))
    return state_dict, index_data


def rename_raw_residual_block(raw_key: str, target_prefix: str) -> str:
    if ".residual.0.gamma" in raw_key:
        return f"{target_prefix}.norm1.gamma"
    if ".residual.2.weight" in raw_key:
        return f"{target_prefix}.conv1.weight"
    if ".residual.2.bias" in raw_key:
        return f"{target_prefix}.conv1.bias"
    if ".residual.3.gamma" in raw_key:
        return f"{target_prefix}.norm2.gamma"
    if ".residual.6.weight" in raw_key:
        return f"{target_prefix}.conv2.weight"
    if ".residual.6.bias" in raw_key:
        return f"{target_prefix}.conv2.bias"
    if ".shortcut.weight" in raw_key:
        return f"{target_prefix}.conv_shortcut.weight"
    if ".shortcut.bias" in raw_key:
        return f"{target_prefix}.conv_shortcut.bias"
    raise KeyError(f"Unsupported residual key: {raw_key}")


def convert_wan_vae_2_2_to_diffusers(raw_state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    converted = {}

    middle_key_mapping = {
        "encoder.middle.0.residual.0.gamma": "encoder.mid_block.resnets.0.norm1.gamma",
        "encoder.middle.0.residual.2.bias": "encoder.mid_block.resnets.0.conv1.bias",
        "encoder.middle.0.residual.2.weight": "encoder.mid_block.resnets.0.conv1.weight",
        "encoder.middle.0.residual.3.gamma": "encoder.mid_block.resnets.0.norm2.gamma",
        "encoder.middle.0.residual.6.bias": "encoder.mid_block.resnets.0.conv2.bias",
        "encoder.middle.0.residual.6.weight": "encoder.mid_block.resnets.0.conv2.weight",
        "encoder.middle.2.residual.0.gamma": "encoder.mid_block.resnets.1.norm1.gamma",
        "encoder.middle.2.residual.2.bias": "encoder.mid_block.resnets.1.conv1.bias",
        "encoder.middle.2.residual.2.weight": "encoder.mid_block.resnets.1.conv1.weight",
        "encoder.middle.2.residual.3.gamma": "encoder.mid_block.resnets.1.norm2.gamma",
        "encoder.middle.2.residual.6.bias": "encoder.mid_block.resnets.1.conv2.bias",
        "encoder.middle.2.residual.6.weight": "encoder.mid_block.resnets.1.conv2.weight",
        "decoder.middle.0.residual.0.gamma": "decoder.mid_block.resnets.0.norm1.gamma",
        "decoder.middle.0.residual.2.bias": "decoder.mid_block.resnets.0.conv1.bias",
        "decoder.middle.0.residual.2.weight": "decoder.mid_block.resnets.0.conv1.weight",
        "decoder.middle.0.residual.3.gamma": "decoder.mid_block.resnets.0.norm2.gamma",
        "decoder.middle.0.residual.6.bias": "decoder.mid_block.resnets.0.conv2.bias",
        "decoder.middle.0.residual.6.weight": "decoder.mid_block.resnets.0.conv2.weight",
        "decoder.middle.2.residual.0.gamma": "decoder.mid_block.resnets.1.norm1.gamma",
        "decoder.middle.2.residual.2.bias": "decoder.mid_block.resnets.1.conv1.bias",
        "decoder.middle.2.residual.2.weight": "decoder.mid_block.resnets.1.conv1.weight",
        "decoder.middle.2.residual.3.gamma": "decoder.mid_block.resnets.1.norm2.gamma",
        "decoder.middle.2.residual.6.bias": "decoder.mid_block.resnets.1.conv2.bias",
        "decoder.middle.2.residual.6.weight": "decoder.mid_block.resnets.1.conv2.weight",
    }
    attention_mapping = {
        "encoder.middle.1.norm.gamma": "encoder.mid_block.attentions.0.norm.gamma",
        "encoder.middle.1.to_qkv.weight": "encoder.mid_block.attentions.0.to_qkv.weight",
        "encoder.middle.1.to_qkv.bias": "encoder.mid_block.attentions.0.to_qkv.bias",
        "encoder.middle.1.proj.weight": "encoder.mid_block.attentions.0.proj.weight",
        "encoder.middle.1.proj.bias": "encoder.mid_block.attentions.0.proj.bias",
        "decoder.middle.1.norm.gamma": "decoder.mid_block.attentions.0.norm.gamma",
        "decoder.middle.1.to_qkv.weight": "decoder.mid_block.attentions.0.to_qkv.weight",
        "decoder.middle.1.to_qkv.bias": "decoder.mid_block.attentions.0.to_qkv.bias",
        "decoder.middle.1.proj.weight": "decoder.mid_block.attentions.0.proj.weight",
        "decoder.middle.1.proj.bias": "decoder.mid_block.attentions.0.proj.bias",
    }
    head_mapping = {
        "encoder.head.0.gamma": "encoder.norm_out.gamma",
        "encoder.head.2.bias": "encoder.conv_out.bias",
        "encoder.head.2.weight": "encoder.conv_out.weight",
        "decoder.head.0.gamma": "decoder.norm_out.gamma",
        "decoder.head.2.bias": "decoder.conv_out.bias",
        "decoder.head.2.weight": "decoder.conv_out.weight",
    }
    quant_mapping = {
        "conv1.weight": "quant_conv.weight",
        "conv1.bias": "quant_conv.bias",
        "conv2.weight": "post_quant_conv.weight",
        "conv2.bias": "post_quant_conv.bias",
    }

    for key, value in raw_state_dict.items():
        if key in middle_key_mapping:
            converted[middle_key_mapping[key]] = value
            continue
        if key in attention_mapping:
            converted[attention_mapping[key]] = value
            continue
        if key in head_mapping:
            converted[head_mapping[key]] = value
            continue
        if key in quant_mapping:
            converted[quant_mapping[key]] = value
            continue
        if key == "encoder.conv1.weight":
            converted["encoder.conv_in.weight"] = value
            continue
        if key == "encoder.conv1.bias":
            converted["encoder.conv_in.bias"] = value
            continue
        if key == "decoder.conv1.weight":
            converted["decoder.conv_in.weight"] = value
            continue
        if key == "decoder.conv1.bias":
            converted["decoder.conv_in.bias"] = value
            continue

        if key.startswith("encoder.downsamples."):
            parts = key.split(".")
            block_idx = int(parts[2])
            inner_idx = int(parts[4])
            if parts[5] in {"residual", "shortcut"}:
                target_prefix = f"encoder.down_blocks.{block_idx}.resnets.{inner_idx}"
                converted[rename_raw_residual_block(key, target_prefix)] = value
                continue
            if parts[5] in {"resample", "time_conv"}:
                suffix = ".".join(parts[5:])
                converted[f"encoder.down_blocks.{block_idx}.downsampler.{suffix}"] = value
                continue
            raise KeyError(f"Unsupported encoder key: {key}")

        if key.startswith("decoder.upsamples."):
            parts = key.split(".")
            block_idx = int(parts[2])
            inner_idx = int(parts[4])
            if parts[5] in {"residual", "shortcut"}:
                target_prefix = f"decoder.up_blocks.{block_idx}.resnets.{inner_idx}"
                converted[rename_raw_residual_block(key, target_prefix)] = value
                continue
            if parts[5] in {"resample", "time_conv"}:
                suffix = ".".join(parts[5:])
                converted[f"decoder.up_blocks.{block_idx}.upsampler.{suffix}"] = value
                continue
            raise KeyError(f"Unsupported decoder key: {key}")

        raise KeyError(f"Unsupported VAE key: {key}")

    return converted


def tensor_count(state_dict: Dict[str, torch.Tensor]) -> int:
    return len(state_dict)


def element_count(state_dict: Dict[str, torch.Tensor]) -> int:
    return int(sum(tensor.numel() for tensor in state_dict.values()))


def validate_exact_match(name: str, model_state_dict: Dict[str, torch.Tensor], converted_state_dict: Dict[str, torch.Tensor]) -> dict:
    model_keys = set(model_state_dict)
    converted_keys = set(converted_state_dict)
    missing = sorted(model_keys - converted_keys)
    unexpected = sorted(converted_keys - model_keys)

    shape_mismatches = []
    for key in sorted(model_keys & converted_keys):
        if tuple(model_state_dict[key].shape) != tuple(converted_state_dict[key].shape):
            shape_mismatches.append(
                {
                    "key": key,
                    "model_shape": tuple(model_state_dict[key].shape),
                    "converted_shape": tuple(converted_state_dict[key].shape),
                }
            )

    report = {
        "name": name,
        "model_tensor_count": tensor_count(model_state_dict),
        "converted_tensor_count": tensor_count(converted_state_dict),
        "model_element_count": element_count(model_state_dict),
        "converted_element_count": element_count(converted_state_dict),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "shape_mismatches": shape_mismatches,
    }
    if missing or unexpected or shape_mismatches:
        raise RuntimeError(f"{name} key or shape mismatch: {json.dumps(report, indent=2)}")
    return report


def copy_config(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def prepare_output_root(output_root: Path) -> None:
    if output_root.is_symlink():
        output_root.unlink()
    output_root.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", default=os.environ.get("WAN_RAW_ROOT"))
    parser.add_argument("--output-root", default=os.environ.get("WAN_MODEL_ID", "models/Wan2.2-TI2V-5B"))
    parser.add_argument("--cache-dir", default=os.environ.get("HF_HOME", "models/hf_cache"))
    parser.add_argument("--report-path", default=os.environ.get("WAN_CONVERSION_REPORT", "outputs/Wan2.2-TI2V-5B_conversion_report.json"))
    parser.add_argument("--max-shard-size", default="5GB")
    parser.add_argument("--components", choices=("all", "transformer", "vae"), default="all")
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    output_root = Path(args.output_root)
    cache_dir = Path(args.cache_dir)
    report_path = Path(args.report_path)

    configs = download_official_configs(cache_dir)
    prepare_output_root(output_root)
    copy_config(configs["model_index.json"], output_root / "model_index.json")

    if report_path.exists():
        report = load_json(report_path)
    else:
        report = {}
    report["raw_root"] = str(raw_root)
    report["output_root"] = str(output_root)

    if args.components in {"all", "transformer"}:
        raw_transformer_state_dict, raw_transformer_index = load_raw_transformer(raw_root)
        converted_transformer_state_dict = convert_wan_transformer_to_diffusers(dict(raw_transformer_state_dict))
        transformer = init_model_from_config(WanTransformer3DModel, configs["transformer/config.json"])
        transformer_report = validate_exact_match(
            "transformer", transformer.state_dict(), converted_transformer_state_dict
        )
        transformer_report["raw_tensor_count"] = tensor_count(raw_transformer_state_dict)
        transformer_report["raw_element_count"] = element_count(raw_transformer_state_dict)
        transformer_report["raw_total_size_bytes"] = int(raw_transformer_index["metadata"]["total_size"])
        transformer.load_state_dict(converted_transformer_state_dict, strict=True)
        transformer.save_pretrained(
            output_root / "transformer",
            safe_serialization=True,
            max_shard_size=args.max_shard_size,
        )
        copy_config(configs["transformer/config.json"], output_root / "transformer" / "config.json")
        report["transformer"] = transformer_report

    if args.components in {"all", "vae"}:
        raw_vae_state_dict = torch.load(raw_root / "Wan2.2_VAE.pth", map_location="cpu")
        converted_vae_state_dict = convert_wan_vae_2_2_to_diffusers(dict(raw_vae_state_dict))
        vae = init_model_from_config(AutoencoderKLWan, configs["vae/config.json"])
        vae_report = validate_exact_match("vae", vae.state_dict(), converted_vae_state_dict)
        vae_report["raw_tensor_count"] = tensor_count(raw_vae_state_dict)
        vae_report["raw_element_count"] = element_count(raw_vae_state_dict)
        vae.load_state_dict(converted_vae_state_dict, strict=True)
        vae.save_pretrained(
            output_root / "vae",
            safe_serialization=True,
            max_shard_size=args.max_shard_size,
        )
        copy_config(configs["vae/config.json"], output_root / "vae" / "config.json")
        report["vae"] = vae_report

    save_json(report_path, report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

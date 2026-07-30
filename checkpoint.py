import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from huggingface_hub import snapshot_download


DIFFUSERS_REPO_ID = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
RAW_REPO_ID = "Wan-AI/Wan2.2-TI2V-5B"
SOURCE_REPO_URL = "https://github.com/Wan-Video/Wan2.2.git"

T5_ALLOW_PATTERNS = [
    "models_t5_umt5-xxl-enc-bf16.pth",
    "google/umt5-xxl/*",
]


def download_snapshot(
    repo_id: str,
    local_dir: Path,
    *,
    allow_patterns: list[str] | None = None,
    revision: str | None = None,
    dry_run: bool = False,
) -> None:
    print(f"[checkpoint] {repo_id}")
    print(f"             -> {local_dir}")
    if allow_patterns:
        print(f"             files: {', '.join(allow_patterns)}")
    if dry_run:
        return

    local_dir.mkdir(parents=True, exist_ok=True)
    kwargs = {
        "repo_id": repo_id,
        "local_dir": str(local_dir),
        "allow_patterns": allow_patterns,
    }
    if revision:
        kwargs["revision"] = revision
    snapshot_download(**kwargs)


def clone_wan_source(local_dir: Path, *, dry_run: bool = False) -> None:
    print(f"[checkpoint] {SOURCE_REPO_URL}")
    print(f"             -> {local_dir}")
    if dry_run:
        return

    if (local_dir / "wan").is_dir():
        print("[checkpoint] Official Wan source already exists; skipping clone.")
        return
    if local_dir.exists() and any(local_dir.iterdir()):
        raise RuntimeError(f"Source directory is not empty: {local_dir}")
    if shutil.which("git") is None:
        raise RuntimeError("git is required to download the official Wan source repository.")

    local_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", SOURCE_REPO_URL, str(local_dir)],
        check=True,
    )


def print_environment(
    diffusers_dir: Path,
    raw_t5_dir: Path | None,
    source_dir: Path | None,
) -> None:
    print("\nDownload complete. Suggested environment variables:")
    if os.name == "nt":
        print(f'$env:WAN_MODEL_ID = "{diffusers_dir}"')
        if raw_t5_dir is not None:
            print(f'$env:WAN_PATH = "{raw_t5_dir}"')
        if source_dir is not None:
            print(f'$env:WAN_SOURCE_ROOT = "{source_dir}"')
        print('$env:SVWAM_TRANSFORMER_PATH = Join-Path $env:WAN_MODEL_ID "transformer"')
    else:
        print(f'export WAN_MODEL_ID="{diffusers_dir}"')
        if raw_t5_dir is not None:
            print(f'export WAN_PATH="{raw_t5_dir}"')
        if source_dir is not None:
            print(f'export WAN_SOURCE_ROOT="{source_dir}"')
        print('export SVWAM_TRANSFORMER_PATH="$WAN_MODEL_ID/transformer"')
    print(
        "\nSVWAM_TRANSFORMER_PATH above initializes training from the Wan base transformer. "
        "For inference or evaluation, replace it with the fine-tuned SV-WAM transformer directory."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Download the official Wan2.2-TI2V-5B Diffusers checkpoint and the "
            "minimal raw assets required for T5 embedding preprocessing."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("checkpoints"),
        help="Destination root (default: checkpoints).",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional Hugging Face revision used for both model repositories.",
    )
    parser.add_argument(
        "--skip-t5-assets",
        action="store_true",
        help="Download only the Diffusers checkpoint.",
    )
    parser.add_argument(
        "--skip-source",
        action="store_true",
        help="Do not clone the official Wan source package used by T5 preprocessing.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print download targets without downloading files.",
    )
    args = parser.parse_args()

    output_dir = args.output_dir.expanduser().resolve()
    diffusers_dir = output_dir / "Wan2.2-TI2V-5B-Diffusers"
    raw_t5_dir = None if args.skip_t5_assets else output_dir / "Wan2.2-TI2V-5B-T5"
    source_dir = None if args.skip_source else output_dir / "Wan2.2-source"

    download_snapshot(
        DIFFUSERS_REPO_ID,
        diffusers_dir,
        revision=args.revision,
        dry_run=args.dry_run,
    )
    if raw_t5_dir is not None:
        download_snapshot(
            RAW_REPO_ID,
            raw_t5_dir,
            allow_patterns=T5_ALLOW_PATTERNS,
            revision=args.revision,
            dry_run=args.dry_run,
        )
    if source_dir is not None:
        clone_wan_source(source_dir, dry_run=args.dry_run)

    if not args.dry_run:
        manifest = {
            "diffusers": {
                "repo_id": DIFFUSERS_REPO_ID,
                "revision": args.revision or "main",
                "path": str(diffusers_dir),
            },
            "raw_t5": None
            if raw_t5_dir is None
            else {
                "repo_id": RAW_REPO_ID,
                "revision": args.revision or "main",
                "allow_patterns": T5_ALLOW_PATTERNS,
                "path": str(raw_t5_dir),
            },
            "source": None
            if source_dir is None
            else {
                "repository": SOURCE_REPO_URL,
                "path": str(source_dir),
            },
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "checkpoint_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )

    print_environment(diffusers_dir, raw_t5_dir, source_dir)


if __name__ == "__main__":
    main()

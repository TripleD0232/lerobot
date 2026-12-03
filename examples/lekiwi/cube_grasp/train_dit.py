"""Trains the language-conditioned diffusion transformer (multi_task_dit) on the multi-color cube dataset.

A thin wrapper around `lerobot-train` with settings that fit an 8 GB laptop GPU (RTX 4060):
  - CLIP ViT-B/32 instead of B/16 for vision and text (4x fewer image tokens; B/16 needs ~12 GB),
  - batch 12 with mixed precision (~6 GB),
  - both cameras resized to 240x240, then a 224x224 crop (random while training),
  - DDIM with 10 denoising steps, so inference is fast enough for 30 FPS control.
On Windows, creating the checkpoints/last symlink needs admin rights or Developer Mode; here it is
skipped with a warning instead of crashing the run (use the numbered checkpoint folders).

Any extra `--key=value` argument is passed through to lerobot-train and overrides the defaults:

    python examples/lekiwi/cube_grasp/train_dit.py
    python examples/lekiwi/cube_grasp/train_dit.py --steps=200000 --batch_size=8
    python examples/lekiwi/cube_grasp/train_dit.py --resume=true --config_path=outputs/train/<run>/checkpoints/<step>/pretrained_model/train_config.json
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import lerobot.scripts.lerobot_train as lerobot_train

DATASET = "rll/lekiwi_grab_color_cube_scripted"
CLIP = "openai/clip-vit-base-patch32"
DEFAULTS = {
    "dataset.repo_id": DATASET,
    "policy.type": "multi_task_dit",
    "policy.device": "cuda",
    "policy.use_amp": "true",
    "policy.push_to_hub": "false",
    "policy.vision_encoder_name": CLIP,
    "policy.text_encoder_name": CLIP,
    "policy.image_resize_shape": "[240,240]",
    "policy.image_crop_shape": "[224,224]",
    "policy.noise_scheduler_type": "DDIM",
    "policy.num_inference_steps": "10",
    "batch_size": "12",
    "steps": "60000",
    "save_freq": "10000",
    "log_freq": "200",
    "num_workers": "4",
    "output_dir": "outputs/train/lekiwi_color_cube_dit",
    "job_name": "lekiwi_color_cube_dit",
}


def build_argv(user_args: list[str]) -> list[str]:
    """Defaults as `--key=value`, minus those the user overrides; user arguments come last."""
    given = {arg.split("=", 1)[0].removeprefix("--") for arg in user_args if arg.startswith("--")}
    if "resume" in given:  # a resumed run takes everything from its saved train_config.json
        return list(user_args)
    return [f"--{k}={v}" for k, v in DEFAULTS.items() if k not in given] + list(user_args)


def _update_last_checkpoint_or_warn(checkpoint_dir: Path) -> None:
    try:
        _original_update_last_checkpoint(checkpoint_dir)
    except OSError as e:  # WinError 1314: symlinks need admin rights or Developer Mode
        logging.warning(
            "Could not point checkpoints/last at %s (%s); use that folder directly", checkpoint_dir, e
        )


_original_update_last_checkpoint = lerobot_train.update_last_checkpoint


def main() -> None:
    lerobot_train.update_last_checkpoint = _update_last_checkpoint_or_warn
    sys.argv = [sys.argv[0], *build_argv(sys.argv[1:])]
    lerobot_train.main()


if __name__ == "__main__":
    main()

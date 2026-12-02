"""LeRobot training with Portable checkpoint pointers and structured metrics."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import time


def record_checkpoint(checkpoint_dir: Path, keep: int = 1) -> None:
    """Publish a completed checkpoint atomically; retain the newest complete checkpoint."""
    checkpoint_dir = Path(checkpoint_dir).resolve()
    config = checkpoint_dir / "pretrained_model/train_config.json"
    def complete(folder):
        return all((folder / file).is_file() for file in (
            "pretrained_model/train_config.json", "pretrained_model/model.safetensors",
            "training_state/training_step.json"))
    if not complete(checkpoint_dir):
        raise ValueError(f"Incomplete checkpoint: {checkpoint_dir}")
    parent = checkpoint_dir.parent
    pending = parent / "latest.json.tmp"
    pending.write_text(json.dumps({"checkpoint": checkpoint_dir.name,
        "config": str(config.relative_to(parent))}, indent=2), encoding="utf-8")
    os.replace(pending, parent / "latest.json")
    candidates = sorted((p for p in parent.iterdir() if p.name.isdigit() and p.is_dir()
                         and not p.is_symlink() and complete(p)),
                        key=lambda p: int(p.name), reverse=True)
    for old in candidates[max(keep, 1):]:
        if old.resolve().parent != parent or old == checkpoint_dir:
            continue
        shutil.rmtree(old)


def main():
    from lerobot.scripts import lerobot_train
    import torch

    original_update = lerobot_train.update_policy
    original_checkpoint = lerobot_train.update_last_checkpoint
    original_processors = lerobot_train.make_pre_post_processors
    original_datasets = lerobot_train.make_train_eval_datasets
    metrics_path = os.environ.get("SMOLVLA_METRICS_PATH")
    from scripts.state_augmentation import StateAugmentation
    augmentation = StateAugmentation.from_environment()
    print(f"Normalized-state training augmentation: {augmentation}", flush=True)
    def datasets_with_training_stats(config):
        train_dataset, eval_dataset = original_datasets(config)
        cache = os.environ.get("TRAIN_DATA_STATS_PATH")
        if cache:
            from scripts.dataset_stats import apply_training_stats
            train_dataset, eval_dataset = apply_training_stats(
                train_dataset, eval_dataset, cache, config.dataset.root, config.dataset.eval_split)
            count = int(train_dataset.meta.stats["action"]["count"][0])
            print(f"Reading source dataset directly; training-only statistics applied in memory ({count} frames).", flush=True)
        return train_dataset, eval_dataset
    def processors_with_resize(*args, **kwargs):
        preprocessor, postprocessor = original_processors(*args, **kwargs)
        config = kwargs.get("policy_cfg") or (args[0] if args else None)
        size = os.environ.get("POLICY_IMAGE_SIZE") or os.environ.get("ACT_IMAGE_SIZE")
        if config is not None and config.type in ("act", "smolvla") and size:
            from scripts.act_resolution import configure_policy_resolution
            height, width = map(int, size.split(","))
            preprocessor = configure_policy_resolution(preprocessor, config, height, width)
            if config.type == 'smolvla':
                print(f"smolvla uses built-in RGB resize to {config.resize_imgs_with_padding}; padding metadata preserved (saved in checkpoint).",flush=True)
            else:
                print(f"act images resized to {width}x{height} before normalization (saved in checkpoint).",flush=True)
        return preprocessor, postprocessor
    def update_with_metrics(*args, **kwargs):
        started = time.perf_counter()
        policy = kwargs.get("policy") if "policy" in kwargs else args[1]
        hook = None
        if policy.config.type in ("smolvla", "act"):
            hook = policy.register_forward_pre_hook(augmentation.forward_hook, with_kwargs=True)
        try:
            result = original_update(*args, **kwargs)
        finally:
            if hook is not None:
                hook.remove()
        metrics = result[0]
        row = {"micro_step": metrics.steps + 1, "wall_time": time.time(),
               **{k: v.val for k, v in metrics.metrics.items()},
               "update_wall_s": time.perf_counter()-started,
               "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30}
        batch = kwargs.get("batch") if "batch" in kwargs else (args[2] if len(args) > 2 else None)
        if batch is not None:
            images = [v for k, v in batch.items() if k.startswith("observation.images.") and isinstance(v, torch.Tensor) and v.ndim >= 4]
            if images:
                row["preprocessed_image_size"] = list(images[0].shape[-2:])
        if not math.isfinite(row["loss"]):
            raise FloatingPointError(f"Non-finite training loss: {row['loss']}")
        if "grad_norm" in row and not math.isfinite(row["grad_norm"]):
            raise FloatingPointError(f"Non-finite gradient norm: {row['grad_norm']}")
        if metrics_path:
            with open(metrics_path, "a", encoding="utf-8") as file:
                file.write(json.dumps(row) + "\n")
        return result
    lerobot_train.update_policy = update_with_metrics
    lerobot_train.update_last_checkpoint = record_checkpoint
    lerobot_train.make_pre_post_processors = processors_with_resize
    lerobot_train.make_train_eval_datasets = datasets_with_training_stats
    try:
        lerobot_train.main()
    finally:
        lerobot_train.update_policy = original_update
        lerobot_train.update_last_checkpoint = original_checkpoint
        lerobot_train.make_pre_post_processors = original_processors
        lerobot_train.make_train_eval_datasets = original_datasets


if __name__ == "__main__":
    main()

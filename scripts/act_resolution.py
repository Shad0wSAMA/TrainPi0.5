"""Persist ACT image resizing as a native LeRobot processor step."""
from __future__ import annotations


def add_act_resize(preprocessor, height=240, width=320):
    from lerobot.processor import ImageCropResizeProcessorStep, NormalizerProcessorStep

    if height <= 0 or width <= 0:
        raise ValueError("ACT image dimensions must be positive")
    # Resize raw [0,1] RGB BEFORE ImageNet normalization: this native step clamps to [0,1].
    existing = [step for step in preprocessor.steps if isinstance(step, ImageCropResizeProcessorStep)]
    if len(existing) > 1:
        raise ValueError("Multiple image crop/resize steps need explicit review before changing resolution")
    crop_params = existing[0].crop_params_dict if existing else None
    steps = [step for step in preprocessor.steps if not isinstance(step, ImageCropResizeProcessorStep)]
    index = next((i for i, step in enumerate(steps) if isinstance(step, NormalizerProcessorStep)), None)
    if index is None:
        raise ValueError("ACT preprocessor has no normalizer; cannot place resize safely")
    steps.insert(index, ImageCropResizeProcessorStep(crop_params_dict=crop_params, resize_size=(height, width)))
    preprocessor.steps = steps
    preprocessor._serialized_state_filenames = None
    return preprocessor

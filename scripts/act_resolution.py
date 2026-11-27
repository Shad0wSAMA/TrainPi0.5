"""Persist ACT processor resizing and SmolVLA's mask-aware native model resizing."""
from __future__ import annotations


def add_act_resize(preprocessor, height=256, width=256):
    from lerobot.processor import ImageCropResizeProcessorStep, NormalizerProcessorStep

    if height <= 0 or width <= 0:
        raise ValueError("Image dimensions must be positive")
    # Resize raw [0,1] RGB BEFORE ImageNet normalization: this native step clamps to [0,1].
    existing = [step for step in preprocessor.steps if isinstance(step, ImageCropResizeProcessorStep)]
    if len(existing) > 1:
        raise ValueError("Multiple image crop/resize steps need explicit review before changing resolution")
    crop_params = existing[0].crop_params_dict if existing else None
    steps = [step for step in preprocessor.steps if not isinstance(step, ImageCropResizeProcessorStep)]
    index = next((i for i, step in enumerate(steps) if isinstance(step, NormalizerProcessorStep)), None)
    if index is None:
        raise ValueError("Policy preprocessor has no normalizer; cannot place resize safely")
    steps.insert(index, ImageCropResizeProcessorStep(crop_params_dict=crop_params, resize_size=(height, width)))
    preprocessor.steps = steps
    preprocessor._serialized_state_filenames = None
    return preprocessor


def configure_policy_resolution(preprocessor, config, height=256, width=256):
    """ACT resizes in its processor; SmolVLA uses its mask-aware built-in model resize."""
    if config.type == 'act':
        return add_act_resize(preprocessor,height,width)
    if config.type != 'smolvla':
        return preprocessor
    import math
    from lerobot.processor import ImageCropResizeProcessorStep
    side=math.ceil(max(height,width)/64)*64
    if tuple(config.resize_imgs_with_padding)!=(side,side):
        raise ValueError('SmolVLA encoder resize does not match requested image size')
    # The generic RGB processor also sees *_is_pad observations and cannot resize them.
    # Remove our previous redundant resize; SmolVLA.prepare_images targets RGB keys itself.
    steps=[]
    for step in preprocessor.steps:
        if isinstance(step,ImageCropResizeProcessorStep):
            if step.crop_params_dict:
                steps.append(ImageCropResizeProcessorStep(crop_params_dict=step.crop_params_dict))
        else:
            steps.append(step)
    preprocessor.steps=steps
    preprocessor._serialized_state_filenames=None
    return preprocessor

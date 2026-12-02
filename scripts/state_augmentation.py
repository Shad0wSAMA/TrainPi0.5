"""Training-only perturbations of normalized ACT / SmolVLA proprioception."""
from dataclasses import asdict, dataclass
import math
import os


@dataclass(frozen=True)
class StateAugmentation:
    noise_std: float = 0.1
    dropout_prob: float = 0.15
    clean_prob: float = 0.5
    left_dropout_prob: float = 0.0

    def __post_init__(self):
        if not math.isfinite(self.noise_std) or self.noise_std < 0:
            raise ValueError("state noise std must be finite and nonnegative")
        for name in ("dropout_prob", "clean_prob", "left_dropout_prob"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between zero and one")

    @classmethod
    def from_environment(cls):
        return cls(**{name: float(os.environ.get(f"SMOLVLA_STATE_{name.upper()}", default))
                      for name, default in asdict(cls()).items()})

    def __call__(self, state):
        import torch

        if state.ndim < 2 or state.shape[-1] != 12:
            raise ValueError("State augmentation requires the project's 12-D left/right joint order")
        # One decision per sample, shared across any observation history.
        mask_shape = (state.shape[0],) + (1,) * (state.ndim - 1)
        active = torch.rand(mask_shape, device=state.device) >= self.clean_prob
        result = state.clone()
        if self.noise_std:
            result = result + torch.randn_like(result) * self.noise_std * active
        if self.left_dropout_prob:
            left_drop = active & (torch.rand(mask_shape, device=state.device) < self.left_dropout_prob)
            result[..., :6] = result[..., :6].masked_fill(left_drop, 0)
        drop = active & (torch.rand(mask_shape, device=state.device) < self.dropout_prob)
        return result.masked_fill(drop, 0)

    def forward_hook(self, module, args, kwargs):
        # The policy receives normalized observations after the training preprocessor.
        batch = kwargs.get("batch") if "batch" in kwargs else args[0]
        augmented = dict(batch)
        augmented["observation.state"] = self(batch["observation.state"])
        if "batch" in kwargs:
            return args, {**kwargs, "batch": augmented}
        return (augmented, *args[1:]), kwargs

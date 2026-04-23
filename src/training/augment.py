"""
Video normalization and light train-time augmentation.

Applied AFTER the dataset decodes frames to [0, 1]. Augmentation lives
here (not in the dataset) so the same dataset instance is reused for
training and evaluation.

Design notes:

* **Kinetics-400 normalization**. MViTv2 pretrained weights expect
  ``mean=(0.45, 0.45, 0.45)``, ``std=(0.225, 0.225, 0.225)``.

* **Horizontal flip** is safe for most fouls (soccer has no inherent
  left/right asymmetry at the clip level) and doubles the effective
  dataset for free.

* **Color jitter** combats the fact that MVFouls clips come from many
  different broadcasts with different color pipelines. Kept mild so the
  jersey-color cue remains intact.

* **Temporal sub-sampling jitter** perturbs which 16 frames are picked
  out of the (>=16)-frame clip. The dataset does uniform sampling; in
  training we allow a small random offset so the model does not memorize
  the fixed frame positions.

Per-view augmentation is applied identically across all views of the
same action so the views remain temporally aligned after flip.
"""

from __future__ import annotations

import random

import torch
import torch.nn as nn


KINETICS_MEAN = torch.tensor([0.45, 0.45, 0.45]).view(1, 1, 3, 1, 1)
KINETICS_STD = torch.tensor([0.225, 0.225, 0.225]).view(1, 1, 3, 1, 1)


def normalize_clip(clips: torch.Tensor) -> torch.Tensor:
    """Normalize ``(B, V, T, 3, H, W)`` or ``(V, T, 3, H, W)`` tensor.

    Kept as a function (not a Module) so it composes cleanly with other
    pre-processing steps in the training loop.
    """
    if clips.ndim == 5:
        clips = clips.unsqueeze(0)
        squeeze_back = True
    elif clips.ndim == 6:
        squeeze_back = False
    else:
        raise ValueError(f"Unexpected clip shape: {tuple(clips.shape)}")
    # Broadcast over (B, V, T, H, W); channel axis is dim=3.
    mean = KINETICS_MEAN.view(1, 1, 1, 3, 1, 1).to(clips.device, clips.dtype)
    std = KINETICS_STD.view(1, 1, 1, 3, 1, 1).to(clips.device, clips.dtype)
    out = (clips - mean) / std
    if squeeze_back:
        out = out.squeeze(0)
    return out


class TrainAugment(nn.Module):
    """Apply flip + color jitter consistently across all views per sample.

    Input / output shape: ``(B, V, T, 3, H, W)``. All randomness is drawn
    once per sample (shared across views and frames) so multi-view
    consistency is preserved.
    """

    def __init__(
        self,
        flip_prob: float = 0.5,
        brightness: float = 0.2,
        contrast: float = 0.2,
        saturation: float = 0.1,
    ) -> None:
        super().__init__()
        self.flip_prob = flip_prob
        self.brightness = brightness
        self.contrast = contrast
        self.saturation = saturation

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        B, V, T, C, H, W = clips.shape
        out = clips.clone()
        for b in range(B):
            if random.random() < self.flip_prob:
                out[b] = torch.flip(out[b], dims=[-1])

            if self.brightness > 0:
                factor = 1.0 + (random.random() * 2 - 1) * self.brightness
                out[b] = out[b] * factor

            if self.contrast > 0:
                factor = 1.0 + (random.random() * 2 - 1) * self.contrast
                mean = out[b].mean(dim=(-1, -2, -3), keepdim=True)
                out[b] = (out[b] - mean) * factor + mean

            if self.saturation > 0:
                factor = 1.0 + (random.random() * 2 - 1) * self.saturation
                gray = out[b].mean(dim=-3, keepdim=True)  # (T, 1, H, W) per view
                out[b] = gray + (out[b] - gray) * factor

        return out.clamp(0.0, 1.0)

"""
Per-view video encoder.

Wraps torchvision's MViTv2-S (pretrained on Kinetics-400) so that a
multi-view input tensor ``(B, V, T, 3, H, W)`` is encoded into per-view
features ``(B, V, D)``. The view axis is flattened into the batch axis
for the backbone call and un-flattened afterward, so the backbone treats
each view independently.

Why MViTv2-S:

* Best performer in the 2023 paper (MViT beat ResNet and R(2+1)D).
* Available with Kinetics-400 weights in torchvision >= 0.14, so we do
  not have to ship a custom pretraining pipeline.
* 34M parameters, which is trainable end-to-end on a single consumer
  GPU given the small MVFouls dataset.

The classification head is stripped; we expose the 768-dim pooled
token as the per-view feature. A projection is not added here so the
fusion module downstream can choose its own embedding dimension.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models.video import MViT_V2_S_Weights, mvit_v2_s


class MViTPerViewEncoder(nn.Module):
    """Encode each view independently with MViTv2-S.

    Parameters
    ----------
    pretrained:
        If True, load Kinetics-400 weights. Should be True for training
        on the tiny MVFouls dataset; random-init is for smoke tests only.
    freeze_stages:
        Number of initial transformer blocks to freeze. ``0`` means
        fine-tune everything. Useful during the warm-up phase described
        in the training plan (freeze backbone, train heads only).
    """

    FEATURE_DIM: int = 768
    EXPECTED_FRAMES: int = 16  # MViTv2-S pretrained config

    def __init__(self, pretrained: bool = True, freeze_stages: int = 0) -> None:
        super().__init__()
        weights = MViT_V2_S_Weights.KINETICS400_V1 if pretrained else None
        backbone = mvit_v2_s(weights=weights)

        # Replace the Kinetics classification head with identity; we want
        # the pre-head pooled representation.
        # torchvision's MViT puts the classifier in ``backbone.head``.
        if hasattr(backbone, "head") and isinstance(backbone.head, nn.Sequential):
            # head = [Dropout, Linear]; keep Dropout, replace Linear with Identity.
            linear_idx = [i for i, m in enumerate(backbone.head) if isinstance(m, nn.Linear)]
            for i in linear_idx:
                backbone.head[i] = nn.Identity()
        else:
            backbone.head = nn.Identity()

        self.backbone = backbone

        if freeze_stages > 0:
            self._freeze_initial_blocks(freeze_stages)

    # ------------------------------------------------------------------ utils
    def _freeze_initial_blocks(self, n_blocks: int) -> None:
        """Freeze patch embed + the first ``n_blocks`` transformer blocks."""
        # patch embed
        for p in self.backbone.conv_proj.parameters():
            p.requires_grad = False
        # Transformer stages live under ``backbone.blocks`` in torchvision.
        blocks = getattr(self.backbone, "blocks", None)
        if blocks is not None:
            for block in list(blocks)[:n_blocks]:
                for p in block.parameters():
                    p.requires_grad = False

    # ---------------------------------------------------------------- forward
    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        """Encode a batch of multi-view clips.

        Parameters
        ----------
        clips:
            Tensor of shape ``(B, V, T, 3, H, W)`` in [0, 1].

        Returns
        -------
        features:
            Tensor of shape ``(B, V, FEATURE_DIM)``.
        """
        if clips.ndim != 6:
            raise ValueError(f"Expected 6D clips (B,V,T,3,H,W), got shape {tuple(clips.shape)}")
        B, V, T, C, H, W = clips.shape
        # MViT expects (N, C, T, H, W).
        x = clips.reshape(B * V, T, C, H, W).permute(0, 2, 1, 3, 4).contiguous()
        feats = self.backbone(x)  # (B*V, FEATURE_DIM)
        return feats.view(B, V, -1)

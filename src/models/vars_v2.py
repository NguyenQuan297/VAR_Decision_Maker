"""
End-to-end VARS-v2 model: encoder -> fusion -> heads.

This module only composes sub-modules; it holds no learnable parameters
of its own. Losses live in the training code (``src/training/losses.py``,
to be added in the next milestone) so this class stays usable for
inference, evaluation, and explainability without importing training
dependencies.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.models.encoder import MViTPerViewEncoder
from src.models.fusion import CrossViewAttention
from src.models.heads import HierarchicalHeads


class VARSv2(nn.Module):
    """Composed model matching the batch dict produced by ``MVFoulsDataset``.

    Expected input (from ``mvfouls_collate``):
        batch['clips']     : (B, V, T, 3, H, W) float32
        batch['view_meta'] : (B, V, 3) float32
        batch['view_mask'] : (B, V) bool

    Returns
    -------
    dict with logits from ``HierarchicalHeads`` plus:
        - ``fused_feature`` : (B, D)   for downstream analysis / contrastive losses
        - ``per_view_quality`` : (B, V) for explanation outputs
    """

    def __init__(
        self,
        feat_dim: int = 768,
        pretrained_backbone: bool = True,
        freeze_backbone_stages: int = 0,
        fusion_layers: int = 2,
        fusion_heads: int = 8,
        fusion_dropout: float = 0.1,
        head_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.encoder = MViTPerViewEncoder(
            pretrained=pretrained_backbone,
            freeze_stages=freeze_backbone_stages,
        )
        assert self.encoder.FEATURE_DIM == feat_dim, (
            f"Encoder feature dim {self.encoder.FEATURE_DIM} != configured {feat_dim}."
        )
        self.fusion = CrossViewAttention(
            dim=feat_dim,
            num_heads=fusion_heads,
            num_layers=fusion_layers,
            dropout=fusion_dropout,
        )
        self.heads = HierarchicalHeads(dim=feat_dim, dropout=head_dropout)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        clips = batch["clips"]         # (B, V, T, 3, H, W)
        view_meta = batch["view_meta"] # (B, V, 3)
        view_mask = batch["view_mask"] # (B, V)

        view_features = self.encoder(clips)                       # (B, V, D)
        fused, quality = self.fusion(view_features, view_mask, view_meta)

        out = self.heads(fused)
        out["fused_feature"] = fused
        out["per_view_quality"] = quality
        return out

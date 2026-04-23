"""
CrossViewAttention: the main architectural change over the 2023 paper.

The paper collapses the per-view feature stack with max- or mean-pooling,
which discards everything one view knows that another does not. Replay
clips, for example, often show the point of contact in slow motion while
the live clip shows position on the pitch; max-pool keeps the strongest
dimension-wise activation and loses the rest.

CrossViewAttention replaces that with a small Transformer encoder:

* A learnable CLS token attends over the per-view features plus all
  view-aware side information. Its output is the multi-view representation.
* Each view embedding is augmented with ``view-type`` information
  (camera index, live/replay flag, replay speed). This is how the module
  learns that replays carry higher signal than live shots, which the
  paper observed empirically but had no mechanism to exploit.
* Padded views are masked out via ``key_padding_mask`` so attention
  never leaks into zero-pad positions when an action has fewer than
  ``max_views`` clips.

A quality / gate head is optional: it scales each view feature by a
learned sigmoid before the Transformer, letting the model downweight
blurry or uninformative views. This does not replace the padding mask;
the mask is binary (real vs pad), while the gate is continuous (quality).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.data.labels import N_CAMERA_TYPES


class CrossViewAttention(nn.Module):
    """Aggregate ``(B, V, D)`` view features into ``(B, D)`` via self-attention.

    Parameters
    ----------
    dim:
        Feature dimension of each view (matches encoder output).
    num_heads:
        Number of attention heads inside the Transformer encoder.
    num_layers:
        Number of TransformerEncoderLayer stacks.
    dropout:
        Dropout applied inside the attention + FFN blocks.
    use_view_quality:
        If True, learn a scalar quality gate per view and scale the
        features before attention.
    """

    def __init__(
        self,
        dim: int = 768,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        use_view_quality: bool = True,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.use_view_quality = use_view_quality

        # Camera-type embedding: discrete vocabulary from the annotations.
        self.camera_embed = nn.Embedding(N_CAMERA_TYPES, dim)
        # Continuous view meta: (is_replay, replay_speed) -> dim.
        self.meta_proj = nn.Sequential(
            nn.Linear(2, dim // 4),
            nn.GELU(),
            nn.Linear(dim // 4, dim),
        )

        # Per-view quality gate (scalar).
        if use_view_quality:
            self.quality_head = nn.Sequential(
                nn.Linear(dim, dim // 4),
                nn.GELU(),
                nn.Linear(dim // 4, 1),
            )

        # Learnable CLS token that aggregates the final answer.
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.out_norm = nn.LayerNorm(dim)

    def _inject_view_meta(
        self,
        view_features: torch.Tensor,  # (B, V, D)
        view_meta: torch.Tensor,       # (B, V, 3) -> [cam_idx, is_replay, replay_speed]
    ) -> torch.Tensor:
        cam_idx = view_meta[..., 0].long().clamp(min=0, max=N_CAMERA_TYPES - 1)
        cam_emb = self.camera_embed(cam_idx)                  # (B, V, D)
        meta_cont = view_meta[..., 1:3]                        # (B, V, 2)
        meta_emb = self.meta_proj(meta_cont)                   # (B, V, D)
        return view_features + cam_emb + meta_emb

    def forward(
        self,
        view_features: torch.Tensor,   # (B, V, D)
        view_mask: torch.Tensor,        # (B, V) bool, True = real view
        view_meta: torch.Tensor,        # (B, V, 3)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (fused_feature, per_view_quality).

        ``per_view_quality`` has shape ``(B, V)`` and is returned so it can
        be exposed in explanation outputs ("the model weighted replay 1
        highest"). It is also multiplied into the view features before
        attention if ``use_view_quality=True``.
        """
        if view_features.ndim != 3:
            raise ValueError(f"Expected (B,V,D) features, got {tuple(view_features.shape)}")
        B, V, D = view_features.shape

        x = self._inject_view_meta(view_features, view_meta)

        # Zero out padded views so the gate head cannot assign them quality.
        x = x * view_mask.unsqueeze(-1).float()

        quality = torch.ones(B, V, device=x.device)
        if self.use_view_quality:
            quality = torch.sigmoid(self.quality_head(x).squeeze(-1))  # (B, V)
            quality = quality * view_mask.float()
            x = x * quality.unsqueeze(-1)

        cls = self.cls_token.expand(B, -1, -1)                         # (B, 1, D)
        tokens = torch.cat([cls, x], dim=1)                            # (B, V+1, D)

        # key_padding_mask: True at positions to IGNORE. CLS is always real.
        cls_keep = torch.zeros(B, 1, dtype=torch.bool, device=x.device)
        pad_mask = torch.cat([cls_keep, ~view_mask], dim=1)            # (B, V+1)

        out = self.transformer(tokens, src_key_padding_mask=pad_mask)
        fused = self.out_norm(out[:, 0, :])                             # (B, D)
        return fused, quality

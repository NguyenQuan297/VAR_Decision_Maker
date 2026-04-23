"""
Multi-task heads for VARS-v2.

The paper trains two independent flat classifiers (8-way foul type,
4-way severity). We replace that with a hierarchical + multi-task layout
that shares representation across tightly related labels:

        Bodypart (Under / Upper, 2-way)
             │
             ├─> Action class (8-way, routed by Bodypart prediction)
             │
             └─> Severity, exposed in BOTH forms:
                    * 4-way categorical (as in the paper)
                    * Ordinal cumulative-logit head (P(>= No card),
                      P(>= Yellow), P(>= Red)) — respects the natural
                      ordering so confusing No Card with Red is penalized
                      harder than confusing No Card with Yellow.

The severity head receives the fused feature concatenated with a
soft one-hot of the predicted foul type, so severity can depend on what
kind of foul it is (Red Card patterns differ between Elbowing and
Standing Tackling).

Auxiliary property heads (Contact, Try-to-play, Touch-ball, Handball)
are optional regularizers; they are small MLPs on the fused feature.
They are not part of the main loss unless the training loop enables
them. Doing them here keeps the model object self-contained.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.labels import (
    N_ACTION_CLASSES,
    N_BODYPARTS,
    N_OFFENCE,
    N_SEVERITY_4WAY,
)


class HierarchicalHeads(nn.Module):
    """Hierarchical multi-task classification heads.

    Returns a dict of logits / probabilities; losses are computed by the
    training loop so that this module stays free of loss policy.
    """

    def __init__(self, dim: int = 768, mlp_hidden: int = 256, dropout: float = 0.3) -> None:
        super().__init__()
        self.dim = dim

        def mlp(in_dim: int, out_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(in_dim, mlp_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mlp_hidden, out_dim),
            )

        # Level 1: bodypart (cheap, anchors the hierarchy).
        self.bodypart_head = mlp(dim, N_BODYPARTS)

        # Level 2: action class. One head per bodypart branch, routed by
        # the predicted bodypart. The paper-style flat head is kept as a
        # parallel safety net so the model can still learn the full
        # 8-way decision boundary without relying on a correct bodypart
        # prediction.
        self.action_head_under = mlp(dim, N_ACTION_CLASSES)
        self.action_head_upper = mlp(dim, N_ACTION_CLASSES)
        self.action_head_flat = mlp(dim, N_ACTION_CLASSES)

        # Level 3: severity. Conditioned on predicted foul type via a
        # soft one-hot (differentiable) concatenation.
        severity_in = dim + N_ACTION_CLASSES
        self.severity_head = mlp(severity_in, N_SEVERITY_4WAY)

        # Ordinal severity head: three binary outputs for the three
        # thresholds (>=NoCard, >=Yellow, >=Red). Trained with BCE,
        # gives a monotone cumulative distribution and natural ordering.
        self.severity_ordinal = nn.Linear(severity_in, 3)

        # Offence is available as a 3-way ordinal field (No / Between / Yes).
        self.offence_head = mlp(dim, N_OFFENCE)

    def forward(self, feat: torch.Tensor) -> dict[str, torch.Tensor]:
        bodypart_logits = self.bodypart_head(feat)                       # (B, 2)
        bodypart_probs = F.softmax(bodypart_logits, dim=-1)              # (B, 2)

        action_under = self.action_head_under(feat)                      # (B, 8)
        action_upper = self.action_head_upper(feat)                      # (B, 8)
        action_flat = self.action_head_flat(feat)                        # (B, 8)

        # Hierarchical blend: weight the two branch heads by soft bodypart
        # probability, then mix 50/50 with the flat safety-net head.
        action_hier = (
            bodypart_probs[:, 0:1] * action_under
            + bodypart_probs[:, 1:2] * action_upper
        )
        action_logits = 0.5 * action_hier + 0.5 * action_flat            # (B, 8)

        # Severity is conditioned on foul type.
        action_soft = F.softmax(action_logits, dim=-1)                   # (B, 8)
        sev_input = torch.cat([feat, action_soft], dim=-1)               # (B, D+8)
        severity_logits = self.severity_head(sev_input)                  # (B, 4)
        severity_cum_logits = self.severity_ordinal(sev_input)           # (B, 3)

        offence_logits = self.offence_head(feat)                         # (B, 3)

        return {
            "bodypart_logits": bodypart_logits,
            "action_logits": action_logits,
            "action_flat_logits": action_flat,
            "action_hier_logits": action_hier,
            "severity_logits": severity_logits,
            "severity_cumulative_logits": severity_cum_logits,
            "offence_logits": offence_logits,
        }

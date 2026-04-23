"""
Multi-task losses for VARS-v2 training.

Design goals:

* **Every loss accepts a boolean label mask.** When a target is -1 (missing
  annotation), the loss for that sample is zeroed out. This lets us train
  on every record that has ANY valid label instead of dropping the
  sample entirely, which is what the paper does.

* **Focal loss for imbalanced classification.** Action class is dominated
  by Standing Tackling (~44%) and Red-card-like severities are <1% of
  data. Focal loss damps the contribution of easy (high-confidence)
  examples so the optimizer spends capacity on hard samples where it
  actually matters.

* **Ordinal cumulative-logit loss for severity.** The 4-way severity
  label has a natural ordering (No Offence < No Card < Yellow < Red).
  Cross-entropy treats every confusion equally; ordinal BCE penalizes
  confusing No Card with Red harder than confusing No Card with Yellow.
  The severity head emits 3 binary outputs; target (>= class k) is the
  k-th cumulative indicator.

* **Multi-task composer** applies per-task weights and also allows the
  caller to override individual task weights via config. Ratio defaults
  come from the improvement plan's rationale: bodypart anchors the
  hierarchy so it gets the highest weight; severity is the downstream
  decision so it gets a bump relative to action-type.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# --- Focal loss ------------------------------------------------------------


class FocalLoss(nn.Module):
    """Multi-class focal loss with optional per-class alpha weighting.

    Ref: Lin et al., "Focal Loss for Dense Object Detection" (2017).
    """

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        if alpha is not None:
            self.register_buffer("alpha", alpha)
        else:
            self.alpha = None  # type: ignore[assignment]

    def forward(
        self,
        logits: torch.Tensor,               # (B, C)
        targets: torch.Tensor,               # (B,) long
        mask: Optional[torch.Tensor] = None, # (B,) bool
    ) -> torch.Tensor:
        if mask is None:
            mask = torch.ones_like(targets, dtype=torch.bool)
        valid = mask & (targets >= 0)
        if valid.sum() == 0:
            return logits.new_zeros(())

        logits_v = logits[valid]
        tgt_v = targets[valid]

        ce = F.cross_entropy(
            logits_v, tgt_v, reduction="none",
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce).clamp(min=1e-8, max=1.0)
        focal = (1.0 - pt) ** self.gamma * ce

        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[tgt_v]
            focal = focal * alpha_t

        return focal.mean()


# --- Ordinal severity loss -------------------------------------------------


class OrdinalBCELoss(nn.Module):
    """Cumulative-logit BCE for 4-way severity.

    Maps severity_4way target ``k`` in {0,1,2,3} to binary vector
    ``[1 if k>=1, 1 if k>=2, 1 if k>=3]`` and applies BCE with the
    three-logit output of ``severity_cumulative_logits``.
    """

    def forward(
        self,
        cumulative_logits: torch.Tensor,  # (B, 3)
        severity_4way: torch.Tensor,      # (B,) long in {-1, 0, 1, 2, 3}
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if mask is None:
            mask = torch.ones_like(severity_4way, dtype=torch.bool)
        valid = mask & (severity_4way >= 0)
        if valid.sum() == 0:
            return cumulative_logits.new_zeros(())

        logits_v = cumulative_logits[valid]       # (N, 3)
        tgt_v = severity_4way[valid]              # (N,)

        thresholds = torch.tensor([1, 2, 3], device=tgt_v.device)
        bin_tgt = (tgt_v.unsqueeze(1) >= thresholds).float()  # (N, 3)

        return F.binary_cross_entropy_with_logits(logits_v, bin_tgt)


# --- Multi-task composer ---------------------------------------------------


@dataclass
class MultiTaskWeights:
    bodypart: float = 1.5
    action: float = 1.5
    severity_ce: float = 1.0
    severity_ordinal: float = 1.0
    offence: float = 0.5


class MultiTaskLoss(nn.Module):
    """Compose masked per-task losses into a single scalar.

    Parameters
    ----------
    action_class_alpha:
        Optional (N_ACTION_CLASSES,) tensor of inverse-frequency weights
        for focal loss on the action head. Computed from the training
        split statistics once at startup.
    weights:
        Relative task weights (see ``MultiTaskWeights``).
    focal_gamma:
        Gamma for the focal loss applied to action & bodypart heads.
    """

    def __init__(
        self,
        action_class_alpha: Optional[torch.Tensor] = None,
        weights: MultiTaskWeights = MultiTaskWeights(),
        focal_gamma: float = 2.0,
        label_smoothing: float = 0.05,
    ) -> None:
        super().__init__()
        self.weights = weights
        self.focal_action = FocalLoss(
            gamma=focal_gamma,
            alpha=action_class_alpha,
            label_smoothing=label_smoothing,
        )
        self.focal_bodypart = FocalLoss(gamma=focal_gamma, label_smoothing=label_smoothing)
        self.ce_severity = nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=label_smoothing)
        self.ordinal_severity = OrdinalBCELoss()
        self.ce_offence = nn.CrossEntropyLoss(ignore_index=-1, label_smoothing=label_smoothing)

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Return a dict with ``total`` plus each component loss for logging."""
        action_tgt = targets["action_class"]
        body_tgt = targets["bodypart"]
        sev4_tgt = targets["severity_4way"]
        off_tgt = targets["offence"]

        l_body = self.focal_bodypart(outputs["bodypart_logits"], body_tgt)
        l_act = self.focal_action(outputs["action_logits"], action_tgt)

        # severity CE handled by ignore_index; still clamp the 4way target
        # so CE sees -100 (ignore) where we stored -1.
        sev_ce_target = sev4_tgt.clone()
        sev_ce_target[sev_ce_target < 0] = -100
        l_sev_ce = self.ce_severity(outputs["severity_logits"], sev_ce_target)

        l_sev_ord = self.ordinal_severity(outputs["severity_cumulative_logits"], sev4_tgt)

        off_ce_target = off_tgt.clone()
        off_ce_target[off_ce_target < 0] = -100
        l_off = self.ce_offence(outputs["offence_logits"], off_ce_target)

        total = (
            self.weights.bodypart * l_body
            + self.weights.action * l_act
            + self.weights.severity_ce * l_sev_ce
            + self.weights.severity_ordinal * l_sev_ord
            + self.weights.offence * l_off
        )

        return {
            "total": total,
            "bodypart": l_body.detach(),
            "action": l_act.detach(),
            "severity_ce": l_sev_ce.detach(),
            "severity_ordinal": l_sev_ord.detach(),
            "offence": l_off.detach(),
        }


# --- Utility: compute class frequencies -> focal alpha --------------------


def inverse_frequency_alpha(counts: torch.Tensor, smoothing: float = 0.1) -> torch.Tensor:
    """Turn a (C,) count tensor into a normalized inverse-frequency weight.

    ``smoothing`` adds a fraction of the mean count to every class so zero
    or very rare classes do not produce exploding weights.
    """
    counts = counts.float()
    smooth = counts + smoothing * counts.mean()
    weights = 1.0 / smooth
    weights = weights * (len(counts) / weights.sum())
    return weights

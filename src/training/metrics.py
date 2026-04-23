"""
Evaluation metrics.

We report the exact numbers the paper reports so comparison is 1:1:

* ``top-1`` and ``top-2`` accuracy (paper's headline metrics)
* ``balanced accuracy`` (BA) — per-class recall averaged — the fair way
  to score models on this heavily imbalanced dataset
* Per-class confusion matrix, useful for analyzing Holding vs Pushing,
  Tackling vs Dive, and No Card vs Yellow patterns we want to fix

Masked variants let us ignore samples whose target is -1 (missing label).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ClassificationStats:
    """Accumulator for top-k accuracy and confusion matrix on ONE task."""

    num_classes: int
    top_k: tuple[int, ...] = (1, 2)

    def __post_init__(self) -> None:
        self.confusion = torch.zeros(self.num_classes, self.num_classes, dtype=torch.long)
        self.correct_topk: dict[int, int] = {k: 0 for k in self.top_k}
        self.total: int = 0

    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """Update counters. Samples with target < 0 are skipped."""
        valid = targets >= 0
        if valid.sum() == 0:
            return
        logits_v = logits[valid].detach().cpu()
        tgt_v = targets[valid].detach().cpu()
        self.total += int(tgt_v.numel())

        preds_topk = logits_v.topk(max(self.top_k), dim=-1).indices  # (N, max_k)
        for k in self.top_k:
            correct = (preds_topk[:, :k] == tgt_v.unsqueeze(1)).any(dim=1).sum().item()
            self.correct_topk[k] += int(correct)

        pred_top1 = preds_topk[:, 0]
        for p, t in zip(pred_top1.tolist(), tgt_v.tolist()):
            self.confusion[int(t), int(p)] += 1

    # --- Derived numbers ----------------------------------------------
    def top_k_accuracy(self, k: int = 1) -> float:
        if self.total == 0:
            return 0.0
        return self.correct_topk[k] / self.total

    def balanced_accuracy(self) -> float:
        """Mean per-class recall (macro average)."""
        row_sums = self.confusion.sum(dim=1).clamp(min=1)
        diag = self.confusion.diagonal().to(torch.float32)
        per_class_recall = diag / row_sums.to(torch.float32)
        present = self.confusion.sum(dim=1) > 0
        if present.sum() == 0:
            return 0.0
        return per_class_recall[present].mean().item()

    def per_class_recall(self) -> torch.Tensor:
        row_sums = self.confusion.sum(dim=1).clamp(min=1).to(torch.float32)
        return self.confusion.diagonal().to(torch.float32) / row_sums

    def summary(self, class_names: list[str] | None = None) -> str:
        lines: list[str] = []
        for k in sorted(self.top_k):
            lines.append(f"  top-{k}:        {self.top_k_accuracy(k):.4f}")
        lines.append(f"  balanced acc: {self.balanced_accuracy():.4f}")
        if class_names is not None:
            lines.append("  per-class recall:")
            for idx, name in enumerate(class_names):
                support = int(self.confusion[idx].sum().item())
                recall = self.per_class_recall()[idx].item() if support > 0 else 0.0
                lines.append(f"    {name:22s} N={support:4d}  recall={recall:.3f}")
        return "\n".join(lines)

    def reset(self) -> None:
        self.confusion.zero_()
        for k in self.top_k:
            self.correct_topk[k] = 0
        self.total = 0

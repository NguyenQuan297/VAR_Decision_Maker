"""
Severity-aware balanced sampler.

Vanilla random sampling on MVFouls is brutal for rare classes: Red Card is
~0.9% of train, High Leg is 3.5%, and Dive is 1%. In practice the optimizer
sees a Red Card sample roughly once per 100 updates, so the gradient never
moves the Red Card boundary.

This sampler computes per-sample weights from TWO signals:

1. **Severity inverse frequency** — rarer severity gets higher weight.
   Red Card boosts drive the balance against the 40%+ Standing Tackling
   majority in the action-class field simultaneously, because most Red
   Card examples are Tackling / Standing Tackling / Elbowing.

2. **Action class inverse frequency** (down-weighted by a softening
   factor) — keeps the upscaling from being so aggressive on a single
   dimension that the model starts to memorize rare classes.

The final weight is the geometric mean of the two, which is stable even
when both factors agree in direction.

Usage:
    weights = compute_sample_weights(dataset)
    sampler = WeightedRandomSampler(weights, num_samples=len(dataset) * 2,
                                    replacement=True)
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Iterable

import torch

from src.data.dataset import MVFoulsDataset
from src.data.labels import N_ACTION_CLASSES, N_SEVERITY_4WAY


def _inverse_frequency(counts: dict[int, int], num_classes: int, floor: float = 1.0) -> list[float]:
    total = sum(counts.values())
    weights: list[float] = []
    for k in range(num_classes):
        c = max(counts.get(k, 0), floor)
        weights.append(total / (num_classes * c))
    return weights


def compute_sample_weights(
    dataset: MVFoulsDataset,
    severity_power: float = 1.0,
    action_power: float = 0.5,
) -> torch.Tensor:
    """Return a (len(dataset),) float tensor of sampling weights.

    Parameters
    ----------
    severity_power:
        Exponent on the inverse-frequency severity weight. Higher values
        push rare severity classes harder; 1.0 is a strict inverse, which
        typically overshoots for a 100:1 imbalance. 0.5-1.0 works well.
    action_power:
        Same idea but for the action-class axis. Usually softer
        (0.3-0.5) so severity rebalancing stays dominant.
    """
    sev_counts: Counter[int] = Counter()
    act_counts: Counter[int] = Counter()
    for s in dataset.samples:
        ann = s.annotation
        if not ann:
            continue
        from src.data.labels import severity_to_4way, action_class_to_idx  # local to avoid cycle
        sev = severity_to_4way(ann.get("Offence", ""), ann.get("Severity", ""))
        act = action_class_to_idx(ann.get("Action class", ""))
        if sev >= 0:
            sev_counts[sev] += 1
        if act >= 0:
            act_counts[act] += 1

    sev_w = _inverse_frequency(sev_counts, N_SEVERITY_4WAY)
    act_w = _inverse_frequency(act_counts, N_ACTION_CLASSES)

    # Per-sample geometric-mean weight.
    weights = torch.empty(len(dataset), dtype=torch.double)
    from src.data.labels import severity_to_4way, action_class_to_idx
    for i, s in enumerate(dataset.samples):
        ann = s.annotation or {}
        sev = severity_to_4way(ann.get("Offence", ""), ann.get("Severity", ""))
        act = action_class_to_idx(ann.get("Action class", ""))
        w_sev = sev_w[sev] ** severity_power if sev >= 0 else 1.0
        w_act = act_w[act] ** action_power if act >= 0 else 1.0
        weights[i] = math.sqrt(w_sev * w_act)

    return weights


def summarize_weight_distribution(
    weights: torch.Tensor,
    dataset: MVFoulsDataset,
) -> str:
    """Produce a one-line summary so we can eyeball the reweighting."""
    from src.data.labels import severity_to_4way, SEVERITY_4WAY
    buckets: dict[int, list[float]] = {k: [] for k in range(N_SEVERITY_4WAY)}
    for w, s in zip(weights.tolist(), dataset.samples):
        ann = s.annotation or {}
        sev = severity_to_4way(ann.get("Offence", ""), ann.get("Severity", ""))
        if sev >= 0:
            buckets[sev].append(float(w))
    lines = ["Sampling weight per severity class (mean):"]
    for k, name in enumerate(SEVERITY_4WAY):
        vals = buckets[k]
        mean = sum(vals) / len(vals) if vals else 0.0
        lines.append(f"  {name:22s} N={len(vals):4d}  mean weight={mean:.3f}")
    return "\n".join(lines)


def iter_sample_targets(dataset: MVFoulsDataset) -> Iterable[tuple[int, int]]:
    """Yield (action_class, severity_4way) for every sample. Helper for tests."""
    from src.data.labels import action_class_to_idx, severity_to_4way
    for s in dataset.samples:
        ann = s.annotation or {}
        yield (
            action_class_to_idx(ann.get("Action class", "")),
            severity_to_4way(ann.get("Offence", ""), ann.get("Severity", "")),
        )

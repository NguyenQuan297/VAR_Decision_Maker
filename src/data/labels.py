"""
Label encoders for SoccerNet-MVFouls annotations.

Design goals (deliberate divergence from the 2023 paper):

* Expose BOTH ordinal (0-5) and categorical (4-way) severity, so downstream
  models can pick the representation that fits their loss function. The paper
  only used the categorical form, which throws away the natural ordering
  between No Card / Yellow / Red and hurts rare-class learning.

* Use sentinel ``-1`` for any missing / ambiguous label rather than dropping
  the record. The main training loop can mask those entries per-task and
  still use the sample for the tasks where the label IS present.

* Map borderline severities (2.0 -> leans Yellow, 4.0 -> leans Red) to the
  nearest hard class when the 4-way label is requested, instead of discarding
  them. This preserves ~15% of the training data the paper drops.
"""

from __future__ import annotations

from typing import Optional


ACTION_CLASSES: list[str] = [
    "Tackling",           # 0
    "Standing tackling",  # 1
    "High leg",           # 2
    "Holding",            # 3
    "Pushing",            # 4
    "Elbowing",           # 5
    "Challenge",          # 6
    "Dive",               # 7
]
N_ACTION_CLASSES = len(ACTION_CLASSES)

SEVERITY_4WAY: list[str] = [
    "No offence",          # 0
    "Offence + No card",   # 1
    "Offence + Yellow",    # 2
    "Offence + Red",       # 3
]
N_SEVERITY_4WAY = len(SEVERITY_4WAY)

OFFENCE_CLASSES: list[str] = ["No offence", "Between", "Offence"]  # ordinal
N_OFFENCE = len(OFFENCE_CLASSES)

BODYPARTS: list[str] = ["Under body", "Upper body"]
N_BODYPARTS = len(BODYPARTS)

# Camera taxonomy for the View Type embedding later used by
# CrossViewAttention. The exact list comes from inspecting train
# annotations; ordering is frequency-descending so that the most common
# cameras get the lowest indices.
CAMERA_TYPES: list[str] = [
    "Main camera center",                # 0
    "Close-up player or field referee",  # 1
    "Close-up behind the goal",          # 2
    "Main behind the goal",              # 3
    "Main camera left",                  # 4
    "Main camera right",                 # 5
    "Spider camera",                     # 6
    "Goal line technology camera",       # 7
    "Close-up corner",                   # 8
    "Close-up side staff",               # 9
    "Inside the goal",                   # 10
    "Other",                             # 11
]
N_CAMERA_TYPES = len(CAMERA_TYPES)
UNKNOWN_CAMERA_IDX = CAMERA_TYPES.index("Other")


def _to_idx(vocab: list[str], value: Optional[str]) -> int:
    """Return index or -1 for missing / unknown."""
    if not value:
        return -1
    try:
        return vocab.index(value)
    except ValueError:
        return -1


def action_class_to_idx(value: Optional[str]) -> int:
    """Map 'Tackling' etc. to [0, 7]. Returns -1 for 'Dont know' or empty."""
    return _to_idx(ACTION_CLASSES, value)


def offence_to_idx(value: Optional[str]) -> int:
    """Map 'No offence' / 'Between' / 'Offence' to [0, 2]. -1 if empty."""
    return _to_idx(OFFENCE_CLASSES, value)


def bodypart_to_idx(value: Optional[str]) -> int:
    """Map 'Under body' / 'Upper body' to [0, 1]. -1 if empty."""
    return _to_idx(BODYPARTS, value)


def camera_type_to_idx(value: Optional[str]) -> int:
    """Map known camera name to its index; unknowns fall into 'Other'."""
    if not value:
        return UNKNOWN_CAMERA_IDX
    try:
        return CAMERA_TYPES.index(value)
    except ValueError:
        return UNKNOWN_CAMERA_IDX


def severity_raw(value: Optional[str]) -> float:
    """Return ordinal severity in [0.0, 5.0] or -1.0 for missing.

    0.0 is reserved for 'No offence' (assigned by the dataset when Offence
    is not 'Offence'); the annotation file only provides 1.0-5.0 for actual
    fouls plus empty string for missing.
    """
    if not value:
        return -1.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return -1.0


def severity_to_4way(offence: Optional[str], severity: Optional[str]) -> int:
    """Collapse (Offence, Severity) to a 4-class label.

    Returns -1 if the record cannot be placed confidently (e.g. Offence is
    'Between' or empty). Borderline severities are mapped to the nearest
    hard class rather than dropped:
        sev <= 1.5   -> No Card
        1.5 < sev <= 3.5 -> Yellow Card
        sev > 3.5    -> Red Card
    """
    if offence == "No offence":
        return 0
    if offence != "Offence":
        return -1  # 'Between' or empty -> unknown
    sev = severity_raw(severity)
    if sev < 0:
        return -1
    if sev <= 1.5:
        return 1  # No card
    if sev <= 3.5:
        return 2  # Yellow card
    return 3      # Red card

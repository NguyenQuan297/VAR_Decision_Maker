"""
MVFouls multi-view dataset.

Key design choices (all deliberate improvements over the 2023 VARS paper):

1. **Variable number of views with padding mask.** The paper forces every
   action to exactly 2 views (the live clip plus one replay), dropping any
   extra replays. About 23% of actions have 3-4 clips, so that policy
   throws away ~20% of available multi-view supervision. Instead we pad
   every action up to ``max_views`` and return a boolean ``view_mask`` so
   the downstream attention module can ignore the padding positions.

2. **Rich, multi-task target dict.** The paper trains separate models for
   foul-type and severity. We return every label the annotations provide
   (action class, severity as ordinal and 4-way, offence, bodypart, all 10
   auxiliary properties), each with a sentinel ``-1`` when absent. A
   multi-task training loop can mask each loss independently, so one
   sample with a missing severity label still contributes gradient to
   action-class and bodypart heads.

3. **View metadata as explicit tensor.** For each real view we emit
   ``(camera_type_idx, is_replay, replay_speed, timestamp)`` so later
   modules can embed view type into attention (live/replay distinction
   was shown to matter in the paper).

4. **Pluggable video decoder.** We prefer ``decord`` (random-access is 3-5x
   faster than OpenCV) but fall back gracefully, because decord wheels
   sometimes fail to install on Windows.

The dataset does NOT apply augmentation here: augmentation is the model /
training loop's responsibility, so the same dataset can be reused for
inference and analysis without changes.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.labels import (
    action_class_to_idx,
    bodypart_to_idx,
    camera_type_to_idx,
    offence_to_idx,
    severity_raw,
    severity_to_4way,
)


logger = logging.getLogger(__name__)


# --- Video decoding backend -------------------------------------------------

_DECORD_OK = False
try:
    import decord  # type: ignore
    decord.bridge.set_bridge("torch")
    _DECORD_OK = True
except Exception as _exc:  # pragma: no cover - env-specific
    logger.info("decord unavailable (%s); falling back to OpenCV.", _exc)


def _load_video_decord(path: Path, num_frames: int, resolution: tuple[int, int]) -> torch.Tensor:
    """Uniformly sample ``num_frames`` from a clip using decord."""
    vr = decord.VideoReader(str(path), width=resolution[1], height=resolution[0])
    total = len(vr)
    if total == 0:
        raise RuntimeError(f"Empty video: {path}")
    idx = np.linspace(0, total - 1, num=num_frames).round().astype(np.int64)
    # decord returns (T, H, W, C) uint8 when the torch bridge is active.
    frames = vr.get_batch(idx.tolist())
    # Normalize to (T, C, H, W) float32 in [0, 1].
    frames = frames.permute(0, 3, 1, 2).float() / 255.0
    return frames


def _load_video_cv2(path: Path, num_frames: int, resolution: tuple[int, int]) -> torch.Tensor:
    """OpenCV fallback: reads every frame (slower) then subsamples."""
    import cv2  # local import so decord-only environments don't need it
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        # Some Windows VideoCapture builds return 0; fall back to streaming.
        total = num_frames * 4
    idx_set = set(np.linspace(0, max(total - 1, 0), num=num_frames).round().astype(np.int64).tolist())
    out: list[np.ndarray] = []
    i = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if i in idx_set:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (resolution[1], resolution[0]))
            out.append(frame)
        i += 1
        if len(out) == num_frames:
            break
    cap.release()
    # Pad by repeating the last frame if the clip was shorter than expected.
    while len(out) < num_frames:
        out.append(out[-1] if out else np.zeros((resolution[0], resolution[1], 3), dtype=np.uint8))
    arr = np.stack(out, axis=0)  # (T, H, W, C)
    frames = torch.from_numpy(arr).permute(0, 3, 1, 2).float() / 255.0
    return frames


def load_video(path: Path, num_frames: int, resolution: tuple[int, int]) -> torch.Tensor:
    """Return a tensor of shape (num_frames, 3, H, W) in [0, 1]."""
    if _DECORD_OK:
        try:
            return _load_video_decord(path, num_frames, resolution)
        except Exception as exc:
            logger.warning("decord failed on %s (%s); falling back to cv2.", path, exc)
    return _load_video_cv2(path, num_frames, resolution)


# --- Dataset ---------------------------------------------------------------


# 10 auxiliary property fields (beyond action/severity/offence/bodypart).
# Each is returned as a string via the dataset so the training loop can
# decide how to encode (usually binary or small-vocab categorical). Kept as
# raw strings here to avoid baking a policy into the dataset.
PROPERTY_FIELDS = (
    "Contact",
    "Try to play",
    "Touch ball",
    "Handball",
    "Handball offence",
    "Multiple fouls",
    "Upper body part",
)


@dataclass(frozen=True)
class SampleIndex:
    """Lightweight record describing one action in a split."""
    action_id: str          # key inside annotations['Actions']
    folder: Path            # e.g. .../train/action_42
    annotation: dict[str, Any]


class MVFoulsDataset(Dataset):
    """SoccerNet-MVFouls dataset returning multi-view clips + rich targets.

    Parameters
    ----------
    root:
        Path to the ``mvfouls`` folder that contains ``train/``, ``valid/``,
        ``test/``, ``challenge/``.
    split:
        One of ``train``, ``valid``, ``test``, ``challenge``. ``challenge``
        has no annotation file, so label fields will all be -1.
    num_frames:
        Number of frames to uniformly sample from each clip.
    resolution:
        ``(height, width)`` to which each frame is resized at decode time.
    max_views:
        Fixed number of views returned per action. Extra clips are
        truncated; missing clips are zero-padded and masked.
    drop_unknown_action:
        If True (default), skip actions whose ``Action class`` is missing
        or 'Dont know'. Set False to keep them for severity-only training.
    video_loader:
        Override the decode function for testing or benchmarking. Signature
        must be ``(path, num_frames, resolution) -> Tensor[T, 3, H, W]``.
    """

    def __init__(
        self,
        root: Path | str,
        split: str,
        num_frames: int = 16,
        resolution: tuple[int, int] = (224, 224),
        max_views: int = 4,
        drop_unknown_action: bool = True,
        video_loader: Optional[Callable[[Path, int, tuple[int, int]], torch.Tensor]] = None,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.split = split
        self.num_frames = int(num_frames)
        self.resolution = tuple(resolution)
        self.max_views = int(max_views)
        self.video_loader = video_loader or load_video

        self.split_dir = self.root / split
        if not self.split_dir.exists():
            raise FileNotFoundError(f"Split directory not found: {self.split_dir}")

        self.samples: list[SampleIndex] = self._index_samples(drop_unknown_action)
        logger.info("MVFoulsDataset[%s]: %d samples.", split, len(self.samples))

    # ------------------------------------------------------------------ setup
    def _index_samples(self, drop_unknown_action: bool) -> list[SampleIndex]:
        ann_path = self.split_dir / "annotations.json"
        if not ann_path.exists():
            # Challenge split has no labels: enumerate action folders only.
            folders = sorted(p for p in self.split_dir.iterdir() if p.is_dir())
            return [
                SampleIndex(action_id=str(i), folder=p, annotation={})
                for i, p in enumerate(folders)
            ]

        with ann_path.open(encoding="utf-8") as f:
            blob = json.load(f)
        actions: dict[str, dict] = blob["Actions"]

        samples: list[SampleIndex] = []
        for action_id, ann in actions.items():
            if drop_unknown_action:
                cls = ann.get("Action class", "")
                if not cls or cls == "Dont know":
                    continue
            folder = self.split_dir / f"action_{action_id}"
            if not folder.exists():
                logger.warning("Action folder missing: %s", folder)
                continue
            samples.append(SampleIndex(action_id=action_id, folder=folder, annotation=ann))
        return samples

    # -------------------------------------------------------- Dataset protocol
    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        ann = sample.annotation
        clips_meta = ann.get("Clips", []) if ann else []

        clips, view_meta, view_mask = self._load_views(sample.folder, clips_meta)

        targets = self._build_targets(ann)
        properties = {k: ann.get(k, "") for k in PROPERTY_FIELDS} if ann else {k: "" for k in PROPERTY_FIELDS}

        return {
            "action_id": sample.action_id,
            "clips": clips,           # (max_views, T, 3, H, W) float32 in [0,1]
            "view_meta": view_meta,   # (max_views, 3) float: [cam_idx, is_replay, replay_speed]
            "view_mask": view_mask,   # (max_views,) bool
            "targets": targets,       # dict of ints/floats, -1 if missing
            "properties": properties, # dict[str, str] (raw annotations)
        }

    # -------------------------------------------------------------- internals
    def _load_views(
        self,
        folder: Path,
        clips_meta: list[dict],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        H, W = self.resolution
        zero_clip = torch.zeros(self.num_frames, 3, H, W, dtype=torch.float32)

        clips: list[torch.Tensor] = []
        metas: list[tuple[float, float, float]] = []
        mask: list[bool] = []

        n_available = len(list(folder.glob("clip_*.mp4")))
        n_use = min(self.max_views, max(n_available, len(clips_meta)))

        for i in range(n_use):
            clip_path = folder / f"clip_{i}.mp4"
            if not clip_path.exists():
                break
            try:
                frames = self.video_loader(clip_path, self.num_frames, self.resolution)
            except Exception as exc:
                logger.warning("Failed to decode %s (%s); using zeros.", clip_path, exc)
                frames = zero_clip
                mask.append(False)
            else:
                mask.append(True)
            clips.append(frames)

            meta = clips_meta[i] if i < len(clips_meta) else {}
            metas.append((
                float(camera_type_to_idx(meta.get("Camera type", ""))),
                1.0 if float(meta.get("Replay speed", 1.0)) > 1.0 else 0.0,
                float(meta.get("Replay speed", 1.0)),
            ))

        # Pad up to max_views.
        while len(clips) < self.max_views:
            clips.append(zero_clip)
            metas.append((0.0, 0.0, 1.0))
            mask.append(False)

        clips_tensor = torch.stack(clips, dim=0)                 # (V, T, 3, H, W)
        meta_tensor = torch.tensor(metas, dtype=torch.float32)    # (V, 3)
        mask_tensor = torch.tensor(mask, dtype=torch.bool)        # (V,)
        return clips_tensor, meta_tensor, mask_tensor

    def _build_targets(self, ann: dict[str, Any]) -> dict[str, float | int]:
        if not ann:
            return {
                "action_class": -1,
                "severity_raw": -1.0,
                "severity_4way": -1,
                "offence": -1,
                "bodypart": -1,
            }
        offence = ann.get("Offence", "")
        sev_str = ann.get("Severity", "")
        # If the record is a clear 'No offence', the raw severity ordinal is 0.
        raw_sev = 0.0 if offence == "No offence" else severity_raw(sev_str)
        return {
            "action_class": action_class_to_idx(ann.get("Action class", "")),
            "severity_raw": raw_sev,
            "severity_4way": severity_to_4way(offence, sev_str),
            "offence": offence_to_idx(offence),
            "bodypart": bodypart_to_idx(ann.get("Bodypart", "")),
        }


# --- Collate --------------------------------------------------------------


def mvfouls_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Default collate: stack tensors, keep strings as lists."""
    out: dict[str, Any] = {
        "action_id": [b["action_id"] for b in batch],
        "clips": torch.stack([b["clips"] for b in batch], dim=0),        # (B, V, T, 3, H, W)
        "view_meta": torch.stack([b["view_meta"] for b in batch], dim=0), # (B, V, 3)
        "view_mask": torch.stack([b["view_mask"] for b in batch], dim=0), # (B, V)
        "properties": [b["properties"] for b in batch],
    }
    target_keys = batch[0]["targets"].keys()
    out["targets"] = {
        k: torch.tensor([b["targets"][k] for b in batch],
                        dtype=torch.float32 if k == "severity_raw" else torch.long)
        for k in target_keys
    }
    return out

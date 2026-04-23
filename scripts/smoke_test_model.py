"""
Smoke test for the VARS-v2 model.

Does NOT load Kinetics-400 weights (that requires a download) so the test
runs offline and fast. It constructs the model with a random-init
backbone, feeds a synthetic batch that matches ``MVFoulsDataset`` output
shapes, and verifies:

  * forward pass runs without shape / device errors
  * all expected keys appear in the output dict
  * output tensor shapes match the declared targets

Usage:
    python scripts/smoke_test_model.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.data.labels import (  # noqa: E402
    N_ACTION_CLASSES,
    N_BODYPARTS,
    N_OFFENCE,
    N_SEVERITY_4WAY,
)
from src.models.vars_v2 import VARSv2  # noqa: E402


def make_fake_batch(B: int = 2, V: int = 4, T: int = 16, H: int = 224, W: int = 224) -> dict:
    return {
        "clips": torch.rand(B, V, T, 3, H, W),
        "view_meta": torch.tensor(
            [[[0, 0, 1.0], [1, 1, 1.8], [0, 0, 1.0], [0, 0, 1.0]]] * B,
            dtype=torch.float32,
        ),
        "view_mask": torch.tensor([[True, True, False, False]] * B),
    }


def main() -> int:
    print("Building VARSv2 (pretrained=False, random init) ...")
    t0 = time.perf_counter()
    model = VARSv2(pretrained_backbone=False).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  done in {time.perf_counter() - t0:.2f}s; params = {n_params / 1e6:.2f}M")

    batch = make_fake_batch(B=2, V=4)
    print("Input shapes:")
    for k, v in batch.items():
        print(f"  {k:12s} = {tuple(v.shape) if torch.is_tensor(v) else v}  dtype={v.dtype}")

    with torch.no_grad():
        t0 = time.perf_counter()
        out = model(batch)
        dt = time.perf_counter() - t0
    print(f"\nforward() took {dt:.2f}s on CPU")

    expected = {
        "bodypart_logits": (2, N_BODYPARTS),
        "action_logits": (2, N_ACTION_CLASSES),
        "action_flat_logits": (2, N_ACTION_CLASSES),
        "action_hier_logits": (2, N_ACTION_CLASSES),
        "severity_logits": (2, N_SEVERITY_4WAY),
        "severity_cumulative_logits": (2, 3),
        "offence_logits": (2, N_OFFENCE),
        "fused_feature": (2, 768),
        "per_view_quality": (2, 4),
    }

    print("\nOutput shapes:")
    ok = True
    for k, shape in expected.items():
        if k not in out:
            print(f"  MISSING key: {k}")
            ok = False
            continue
        got = tuple(out[k].shape)
        match = "OK" if got == shape else "MISMATCH"
        if got != shape:
            ok = False
        print(f"  {k:30s} {got!s:25s} expected {shape}   {match}")

    # Sanity: quality should be zero at padded positions.
    quality = out["per_view_quality"]
    mask = batch["view_mask"]
    pad_quality = quality[~mask]
    if pad_quality.abs().max().item() > 1e-6:
        print(f"  WARNING: quality on padded views is nonzero (max {pad_quality.abs().max():.4f})")
        ok = False
    else:
        print("  padded-view quality is zero: OK")

    if not ok:
        return 1
    print("\nAll shapes look good.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

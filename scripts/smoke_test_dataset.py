"""
Smoke test for MVFoulsDataset.

Loads one sample from each split, prints shapes / targets, then builds a
DataLoader with batch_size=2 and prints the batched shapes. Run this after
installing dependencies to verify:

  * video decoder works (decord or opencv fallback)
  * annotations parse correctly
  * padding and masking produce the expected shapes
  * no silent label-encoding bugs

Usage:
    python scripts/smoke_test_dataset.py
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from torch.utils.data import DataLoader


# Make the ``src`` package importable when running as a script.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import MVFoulsDataset, mvfouls_collate  # noqa: E402


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    load_dotenv(REPO_ROOT / ".env")
    data_dir = Path(os.environ.get("SOCCERNET_DATA_DIR", "./data/SoccerNet")).resolve()
    mvfouls_root = data_dir / "mvfouls"
    if not mvfouls_root.exists():
        print(f"ERROR: {mvfouls_root} does not exist.", file=sys.stderr)
        return 1

    for split in ("train", "valid", "test"):
        print(f"\n=== split={split} ===")
        t0 = time.perf_counter()
        ds = MVFoulsDataset(root=mvfouls_root, split=split, num_frames=16,
                            resolution=(224, 224), max_views=4)
        print(f"len(dataset)={len(ds)}  (index build {time.perf_counter() - t0:.2f}s)")

        t0 = time.perf_counter()
        sample = ds[0]
        print(f"first sample load took {time.perf_counter() - t0:.2f}s")
        print(f"  action_id  = {sample['action_id']}")
        print(f"  clips      = {tuple(sample['clips'].shape)} dtype={sample['clips'].dtype}")
        print(f"  view_meta  = {tuple(sample['view_meta'].shape)}")
        print(f"  view_mask  = {sample['view_mask'].tolist()}")
        print(f"  targets    = {sample['targets']}")
        print(f"  properties = {sample['properties']}")

        loader = DataLoader(ds, batch_size=2, collate_fn=mvfouls_collate, num_workers=0)
        batch = next(iter(loader))
        print("  batched:")
        print(f"    clips     = {tuple(batch['clips'].shape)}")
        print(f"    view_meta = {tuple(batch['view_meta'].shape)}")
        print(f"    view_mask = {tuple(batch['view_mask'].shape)}")
        print(f"    targets   = {{ {', '.join(f'{k}:{tuple(v.shape)}' for k,v in batch['targets'].items())} }}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

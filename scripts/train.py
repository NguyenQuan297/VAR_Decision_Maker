"""
Entry point for VARS-v2 training.

Usage examples:
    # Default config, single GPU, AMP bf16
    python scripts/train.py

    # Small-VRAM safe run: batch 1, accumulate to 8
    python scripts/train.py --batch-size 1 --grad-accum-steps 8

    # Fast sanity run: 1 epoch, no pretrained weights, CPU
    python scripts/train.py --epochs 1 --no-pretrained --amp-dtype fp32

The CLI just flips fields on ``TrainConfig`` and calls ``train.train``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.training.train import TrainConfig, train  # noqa: E402


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train VARS-v2 on SoccerNet-MVFouls")
    # Data
    p.add_argument("--data-root", type=Path, default=None,
                   help="Path to the mvfouls directory (overrides SOCCERNET_DATA_DIR).")
    p.add_argument("--output-dir", type=Path, default=Path("./runs/vars_v2"))
    p.add_argument("--num-workers", type=int, default=4)

    # Model
    p.add_argument("--no-pretrained", action="store_true",
                   help="Disable Kinetics-400 weights (use random init).")
    p.add_argument("--freeze-backbone-stages", type=int, default=0)
    p.add_argument("--fusion-layers", type=int, default=2)
    p.add_argument("--fusion-heads", type=int, default=8)

    # Optimization
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum-steps", type=int, default=4)
    p.add_argument("--lr-backbone", type=float, default=1e-4)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--amp-dtype", choices=["fp16", "bf16", "fp32"], default="bf16")

    # Sampling / eval
    p.add_argument("--oversample-factor", type=float, default=2.0)
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)

    # Resume
    p.add_argument("--resume", type=Path, default=None,
                   help="Path to a last.pt checkpoint to resume from. Silently "
                        "ignored if the file does not exist, so the same CLI "
                        "can start fresh or resume depending on state.")

    return p.parse_args()


def _resolve_data_root(cli: Path | None) -> Path:
    if cli is not None:
        return cli
    load_dotenv(REPO_ROOT / ".env")
    base = os.environ.get("SOCCERNET_DATA_DIR", "./data/SoccerNet")
    return Path(base).resolve() / "mvfouls"


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = TrainConfig(
        data_root=_resolve_data_root(args.data_root),
        output_dir=args.output_dir,
        num_workers=args.num_workers,
        pretrained_backbone=not args.no_pretrained,
        freeze_backbone_stages=args.freeze_backbone_stages,
        fusion_layers=args.fusion_layers,
        fusion_heads=args.fusion_heads,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr_backbone=args.lr_backbone,
        lr_head=args.lr_head,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        amp_dtype=args.amp_dtype,
        oversample_factor=args.oversample_factor,
        eval_every=args.eval_every,
        log_every=args.log_every,
        seed=args.seed,
        resume_from=args.resume,
    )

    logging.getLogger(__name__).info("Data root: %s", cfg.data_root)
    result = train(cfg)
    print("\n=== Training complete ===")
    print(f"Best severity balanced accuracy: {result['best_severity_bal_acc']:.4f}")
    print(f"Checkpoint: {result['best_checkpoint']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Training loop for VARS-v2.

Features baked in from the start:

* **Mixed precision (AMP)** with ``torch.amp.autocast`` + ``GradScaler``.
  MViTv2-S + multi-view activations use ~2-3x more memory in fp32 than is
  practical on a single consumer GPU; fp16 or bf16 cuts that down.

* **Gradient accumulation.** Effective batch size = ``batch_size *
  accum_steps``. Lets us hold effective batch ~16 even when VRAM only
  fits ``batch_size=2`` per step.

* **Warmup + cosine LR schedule.** Linear warmup over the first
  ``warmup_steps`` avoids the destabilization that cold starts cause
  when fine-tuning a pretrained backbone, and cosine lets us finish at
  a near-zero LR for a final accuracy bump.

* **Severity-balanced sampling** via ``WeightedRandomSampler`` seeded
  from the training split's class counts.

* **Validation after every epoch** reports top-1 / top-2 / balanced
  accuracy per task, mirroring the paper's reporting format.

* **Best-model checkpointing** keyed on validation balanced accuracy of
  the severity head (the paper's hardest metric and the end-user
  decision).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data.dataset import MVFoulsDataset, mvfouls_collate
from src.data.labels import (
    ACTION_CLASSES,
    BODYPARTS,
    N_ACTION_CLASSES,
    SEVERITY_4WAY,
)
from src.models.vars_v2 import VARSv2
from src.training.augment import TrainAugment, normalize_clip
from src.training.losses import (
    MultiTaskLoss,
    MultiTaskWeights,
    inverse_frequency_alpha,
)
from src.training.metrics import ClassificationStats
from src.training.sampler import compute_sample_weights, summarize_weight_distribution


logger = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    data_root: Path = Path("./data/SoccerNet/mvfouls")
    output_dir: Path = Path("./runs/vars_v2")

    # Data
    num_frames: int = 16
    resolution: tuple[int, int] = (224, 224)
    max_views: int = 4
    num_workers: int = 4
    pin_memory: bool = True

    # Model
    pretrained_backbone: bool = True
    freeze_backbone_stages: int = 0  # warmup phase sets this >0
    fusion_layers: int = 2
    fusion_heads: int = 8

    # Optimization
    epochs: int = 25
    batch_size: int = 2
    grad_accum_steps: int = 4            # effective batch = 8
    lr_backbone: float = 1e-4
    lr_head: float = 1e-3
    weight_decay: float = 0.05
    warmup_steps: int = 200
    max_grad_norm: float = 1.0
    amp_dtype: str = "bf16"               # "fp16" or "bf16" or "fp32"

    # Loss weights
    loss_weights: MultiTaskWeights = field(default_factory=MultiTaskWeights)

    # Sampler
    oversample_factor: float = 2.0        # num_samples = len(dataset) * factor

    # Eval / checkpointing
    eval_every: int = 1                    # epochs
    save_best_metric: str = "severity_bal_acc"
    log_every: int = 20                    # iters
    resume_from: Optional[Path] = None      # path to last.pt to resume

    # Reproducibility
    seed: int = 42


# --- Helpers ---------------------------------------------------------------


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _amp_dtype(name: str) -> Optional[torch.dtype]:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    return None


def _build_dataloaders(cfg: TrainConfig) -> tuple[DataLoader, DataLoader]:
    train_ds = MVFoulsDataset(
        root=cfg.data_root, split="train",
        num_frames=cfg.num_frames, resolution=cfg.resolution,
        max_views=cfg.max_views,
    )
    valid_ds = MVFoulsDataset(
        root=cfg.data_root, split="valid",
        num_frames=cfg.num_frames, resolution=cfg.resolution,
        max_views=cfg.max_views,
    )

    weights = compute_sample_weights(train_ds)
    logger.info("\n%s", summarize_weight_distribution(weights, train_ds))
    sampler = WeightedRandomSampler(
        weights.double().tolist(),
        num_samples=int(len(train_ds) * cfg.oversample_factor),
        replacement=True,
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, sampler=sampler,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
        collate_fn=mvfouls_collate, drop_last=True,
    )
    valid_loader = DataLoader(
        valid_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=cfg.pin_memory,
        collate_fn=mvfouls_collate,
    )
    return train_loader, valid_loader


def _build_action_alpha(train_ds: MVFoulsDataset) -> torch.Tensor:
    counts = torch.zeros(N_ACTION_CLASSES, dtype=torch.long)
    from src.data.labels import action_class_to_idx
    for s in train_ds.samples:
        idx = action_class_to_idx((s.annotation or {}).get("Action class", ""))
        if idx >= 0:
            counts[idx] += 1
    return inverse_frequency_alpha(counts)


def _make_optimizer(model: VARSv2, cfg: TrainConfig) -> AdamW:
    backbone_params = list(model.encoder.parameters())
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    return AdamW(
        [
            {"params": backbone_params, "lr": cfg.lr_backbone},
            {"params": head_params, "lr": cfg.lr_head},
        ],
        weight_decay=cfg.weight_decay,
    )


def _make_lr_lambda(cfg: TrainConfig, total_steps: int):
    warmup = max(1, cfg.warmup_steps)

    def lam(step: int) -> float:
        if step < warmup:
            return step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return lam


def _batch_to_device(batch: dict, device: torch.device) -> dict:
    batch["clips"] = batch["clips"].to(device, non_blocking=True)
    batch["view_meta"] = batch["view_meta"].to(device, non_blocking=True)
    batch["view_mask"] = batch["view_mask"].to(device, non_blocking=True)
    batch["targets"] = {k: v.to(device, non_blocking=True) for k, v in batch["targets"].items()}
    return batch


# --- Training loop ---------------------------------------------------------


def train(cfg: TrainConfig) -> dict:
    torch.manual_seed(cfg.seed)

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    device = _select_device()
    amp_dtype = _amp_dtype(cfg.amp_dtype)
    use_scaler = amp_dtype == torch.float16

    logger.info("Device: %s; AMP dtype: %s", device, cfg.amp_dtype)

    train_loader, valid_loader = _build_dataloaders(cfg)
    logger.info("Train iters/epoch = %d  Valid iters = %d",
                len(train_loader), len(valid_loader))

    model = VARSv2(
        pretrained_backbone=cfg.pretrained_backbone,
        freeze_backbone_stages=cfg.freeze_backbone_stages,
        fusion_layers=cfg.fusion_layers,
        fusion_heads=cfg.fusion_heads,
    ).to(device)

    action_alpha = _build_action_alpha(train_loader.dataset)
    loss_fn = MultiTaskLoss(
        action_class_alpha=action_alpha,
        weights=cfg.loss_weights,
    ).to(device)

    optim = _make_optimizer(model, cfg)
    total_steps = len(train_loader) * cfg.epochs // cfg.grad_accum_steps
    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, _make_lr_lambda(cfg, total_steps))
    scaler = GradScaler("cuda", enabled=use_scaler)

    augment = TrainAugment().to(device)
    best_metric = -1.0
    best_path = cfg.output_dir / "best.pt"
    last_path = cfg.output_dir / "last.pt"

    # --- Resume from checkpoint if requested ------------------------------
    start_epoch = 0
    if cfg.resume_from is not None and Path(cfg.resume_from).exists():
        logger.info("Resuming from %s", cfg.resume_from)
        ckpt = torch.load(cfg.resume_from, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optim.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_scaler and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        best_metric = float(ckpt.get("best_metric", -1.0))
        logger.info("Resumed at epoch=%d  best_metric=%.4f", start_epoch, best_metric)

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        t_epoch = time.perf_counter()
        running_loss = 0.0
        running_n = 0

        optim.zero_grad(set_to_none=True)
        for it, batch in enumerate(train_loader):
            batch = _batch_to_device(batch, device)
            # Augment in [0, 1] space, then normalize to Kinetics stats.
            clips = augment(batch["clips"])
            batch["clips"] = normalize_clip(clips)

            ctx = autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype else _noop()
            with ctx:
                outputs = model(batch)
                losses = loss_fn(outputs, batch["targets"])
                loss = losses["total"] / cfg.grad_accum_steps

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (it + 1) % cfg.grad_accum_steps == 0:
                if use_scaler:
                    scaler.unscale_(optim)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                if use_scaler:
                    scaler.step(optim)
                    scaler.update()
                else:
                    optim.step()
                scheduler.step()
                optim.zero_grad(set_to_none=True)

            running_loss += float(losses["total"].detach())
            running_n += 1

            if (it + 1) % cfg.log_every == 0:
                logger.info(
                    "epoch %d iter %d/%d  total=%.4f  body=%.4f act=%.4f sevCE=%.4f sevOrd=%.4f off=%.4f  lr=%.2e",
                    epoch, it + 1, len(train_loader),
                    running_loss / running_n,
                    float(losses["bodypart"]), float(losses["action"]),
                    float(losses["severity_ce"]), float(losses["severity_ordinal"]),
                    float(losses["offence"]),
                    optim.param_groups[0]["lr"],
                )

        logger.info("epoch %d finished in %.1fs  mean_train_loss=%.4f",
                    epoch, time.perf_counter() - t_epoch, running_loss / max(1, running_n))

        if (epoch + 1) % cfg.eval_every == 0:
            metrics = evaluate(model, valid_loader, device, amp_dtype)
            logger.info("VALID epoch %d:\n%s", epoch, format_metrics(metrics))
            key_metric = metrics["severity"]["balanced_acc"]
            if key_metric > best_metric:
                best_metric = key_metric
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "metrics": metrics,
                    "config": cfg.__dict__,
                }, best_path)
                logger.info("Saved new best checkpoint -> %s  (severity BA=%.4f)",
                            best_path, best_metric)

        # Always save a resumable snapshot after every epoch so Colab
        # disconnects do not cost hours of work.
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optim.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_scaler else None,
            "epoch": epoch,
            "best_metric": best_metric,
            "config": cfg.__dict__,
        }, last_path)

    return {"best_severity_bal_acc": best_metric, "best_checkpoint": str(best_path)}


# --- Evaluation ------------------------------------------------------------


class _NoopCtx:
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        return False


def _noop():
    return _NoopCtx()


@torch.no_grad()
def evaluate(
    model: VARSv2,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
) -> dict:
    model.eval()
    action_stats = ClassificationStats(N_ACTION_CLASSES, top_k=(1, 2))
    severity_stats = ClassificationStats(len(SEVERITY_4WAY), top_k=(1, 2))
    bodypart_stats = ClassificationStats(len(BODYPARTS), top_k=(1,))

    for batch in loader:
        batch = _batch_to_device(batch, device)
        batch["clips"] = normalize_clip(batch["clips"])
        ctx = autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype else _noop()
        with ctx:
            out = model(batch)
        tgt = batch["targets"]
        action_stats.update(out["action_logits"], tgt["action_class"])
        severity_stats.update(out["severity_logits"], tgt["severity_4way"])
        bodypart_stats.update(out["bodypart_logits"], tgt["bodypart"])

    return {
        "action": {
            "top1": action_stats.top_k_accuracy(1),
            "top2": action_stats.top_k_accuracy(2),
            "balanced_acc": action_stats.balanced_accuracy(),
            "stats": action_stats,
        },
        "severity": {
            "top1": severity_stats.top_k_accuracy(1),
            "top2": severity_stats.top_k_accuracy(2),
            "balanced_acc": severity_stats.balanced_accuracy(),
            "stats": severity_stats,
        },
        "bodypart": {
            "top1": bodypart_stats.top_k_accuracy(1),
            "balanced_acc": bodypart_stats.balanced_accuracy(),
            "stats": bodypart_stats,
        },
    }


def format_metrics(metrics: dict) -> str:
    lines = ["  Action head:", metrics["action"]["stats"].summary(ACTION_CLASSES)]
    lines.append("  Severity head:")
    lines.append(metrics["severity"]["stats"].summary(SEVERITY_4WAY))
    lines.append("  Bodypart head:")
    lines.append(metrics["bodypart"]["stats"].summary(BODYPARTS))
    return "\n".join(lines)

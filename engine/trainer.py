"""
Training engine for DentalRTDETRv2.
Handles:
  - Single-GPU and multi-GPU (DDP) training
  - Three-stage cascade training loop
  - Mixed precision (torch.amp)
  - Gradient clipping
  - LR scheduling (cosine + warmup)
  - Checkpoint saving & resuming
  - TensorBoard + optional W&B logging
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from models.dental_rtdetrv2 import DentalRTDETRv2
from losses.criterion import DentalCriterion


class WarmupScheduler:
    """Linear warmup wrapping a base scheduler."""

    def __init__(self, optimizer, warmup_steps: int, base_scheduler):
        self.optimizer      = optimizer
        self.warmup_steps   = warmup_steps
        self.base_scheduler = base_scheduler
        self.step_count     = 0
        self._base_lrs      = [pg["lr"] for pg in optimizer.param_groups]

    def step(self):
        self.step_count += 1
        if self.step_count <= self.warmup_steps:
            scale = self.step_count / max(1, self.warmup_steps)
            for pg, base_lr in zip(self.optimizer.param_groups, self._base_lrs):
                pg["lr"] = base_lr * scale
        else:
            self.base_scheduler.step()

    def state_dict(self):
        return {"step_count": self.step_count, "base": self.base_scheduler.state_dict()}

    def load_state_dict(self, d):
        self.step_count = d["step_count"]
        self.base_scheduler.load_state_dict(d["base"])


class Trainer:
    def __init__(
        self,
        model:     DentalRTDETRv2,
        criterion: DentalCriterion,
        train_loader: DataLoader,
        val_loader:   DataLoader,
        cfg:          dict,
        output_dir:   str = "outputs",
        stage:        int = 2,
        device:       str = "cuda",
    ):
        self.model        = model.to(device)
        self.criterion    = criterion.to(device)
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.cfg          = cfg
        self.stage        = stage
        self.device       = torch.device(device)
        self.output_dir   = Path(output_dir) / f"stage{stage}"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Optimiser — separate LRs for backbone vs head
        backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
        other_params    = [p for n, p in model.named_parameters()
                   if not n.startswith("backbone") and p.requires_grad]

        self.optimizer = AdamW([
            {"params": backbone_params, "lr": cfg.get("lr_backbone", 1e-5)},
            {"params": other_params,    "lr": cfg.get("lr",          1e-4)},
        ], weight_decay=cfg.get("weight_decay", 1e-4))

        epochs       = cfg.get("epochs", 50)
        total_steps  = max(1, epochs * max(1, len(train_loader)))
        base_sched   = CosineAnnealingLR(self.optimizer, T_max=total_steps, eta_min=1e-6)
        warmup_steps = cfg.get("warmup_steps", 500)
        self.scheduler = WarmupScheduler(self.optimizer, warmup_steps, base_sched)

        self.scaler    = GradScaler(enabled=cfg.get("amp", True))
        self.writer    = SummaryWriter(str(self.output_dir / "tb"))
        self.epochs    = epochs
        self.clip_grad = cfg.get("clip_grad", 0.1)
        self.best_map  = 0.0
        self.start_epoch = 0

        # Optional W&B
        if cfg.get("wandb", False):
            import wandb
            wandb.init(project="dental_ai", name=f"stage{stage}", config=cfg)

    # ─────────────────────────────────────────────────────────────────────────
    def train(self) -> None:
        for epoch in range(self.start_epoch, self.epochs):
            self.model.train()
            epoch_losses = self._train_one_epoch(epoch)

            # Validation every N epochs
            if (epoch + 1) % self.cfg.get("val_interval", 5) == 0:
                from engine.evaluator import evaluate
                metrics = evaluate(self.model, self.val_loader, self.device, self.stage)
                map50 = metrics.get("map50", 0.0)
                print(f"[Epoch {epoch+1}] mAP@50: {map50:.4f}")
                self.writer.add_scalar("val/mAP50", map50, epoch)
                if map50 > self.best_map:
                    self.best_map = map50
                    self._save_checkpoint(epoch, tag="best")

            self._save_checkpoint(epoch, tag="last")

            # Log losses
            for k, v in epoch_losses.items():
                self.writer.add_scalar(f"train/{k}", v, epoch)

        self.writer.close()
        print(f"[Trainer] Stage {self.stage} done. Best mAP@50: {self.best_map:.4f}")

    # ─────────────────────────────────────────────────────────────────────────
    def _train_one_epoch(self, epoch: int) -> dict[str, float]:
        total_losses: dict[str, float] = {}
        n_batches = len(self.train_loader)

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch + 1}/{self.epochs}", leave=False)
        for step, (images, targets) in enumerate(pbar):
            images  = images.to(self.device)
            targets = [{k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                        for k, v in t.items()} for t in targets]

            with autocast(enabled=self.cfg.get("amp", True)):
                outputs = self.model(images, targets)
                losses  = self.criterion(outputs, targets)
                loss    = losses["loss_total"]

            self.optimizer.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()

            if self.clip_grad > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.clip_grad
                )

            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            # Accumulate
            for k, v in losses.items():
                total_losses[k] = total_losses.get(k, 0.0) + v.item()

            pbar.set_postfix(loss=f"{loss.item():.4f}")

        return {k: v / n_batches for k, v in total_losses.items()}

    # ─────────────────────────────────────────────────────────────────────────
    def _save_checkpoint(self, epoch: int, tag: str = "last") -> None:
        ckpt = {
            "epoch":    epoch,
            "model":    self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "best_map": self.best_map,
            "stage":    self.stage,
        }
        path = self.output_dir / f"{tag}.pth"
        torch.save(ckpt, path)

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.start_epoch = ckpt["epoch"] + 1
        self.best_map    = ckpt.get("best_map", 0.0)
        print(f"[Trainer] Resumed from epoch {self.start_epoch}")

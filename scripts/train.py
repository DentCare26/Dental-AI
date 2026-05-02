from __future__ import annotations

import argparse
from pathlib import Path

import torch

from datasets import build_dataloader
from engine import Trainer
from losses import build_criterion
from models import DentalRTDETRv2
from utils import load_yaml


def parse_args():
    p = argparse.ArgumentParser("Dental RT-DETRv2 training")
    p.add_argument("--config", required=True, help="Stage training YAML")
    p.add_argument("--model-config", default=None, help="Model YAML (overrides stage YAML model_config)")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume", default=None, help="Resume from trainer checkpoint (last/best.pth)")
    p.add_argument("--init-ckpt", default=None, help="Initialize model weights (stage warm-start)")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_yaml(args.config)

    model_cfg_path = args.model_config or cfg.get("model_config")
    if not model_cfg_path:
        raise ValueError("Missing model config. Set --model-config or model_config in stage YAML.")
    model_cfg = load_yaml(model_cfg_path)

    stage = int(cfg["stage"])
    print(f"[train] Stage {stage}")

    with_masks = stage >= 2
    with_disease = stage == 3

    train_loader = build_dataloader(
        ann_file=cfg["train_ann"],
        img_dir=cfg["train_img_dir"],
        split="train",
        img_size=tuple(cfg.get("img_size", [1280, 640])),
        batch_size=int(cfg.get("batch_size", 2)),
        num_workers=int(cfg.get("num_workers", 4)),
        with_masks=with_masks,
        with_disease=with_disease,
    )

    val_loader = build_dataloader(
        ann_file=cfg["val_ann"],
        img_dir=cfg["val_img_dir"],
        split="val",
        img_size=tuple(cfg.get("img_size", [1280, 640])),
        batch_size=int(cfg.get("batch_size", 2)),
        num_workers=int(cfg.get("num_workers", 4)),
        with_masks=with_masks,
        with_disease=with_disease,
    )

    model = DentalRTDETRv2(model_cfg, stage=stage)

    init_ckpt = args.init_ckpt or cfg.get("init_ckpt")
    if init_ckpt:
        print(f"[train] Loading init checkpoint: {init_ckpt}")
        model.load_stage_weights(init_ckpt, strict=False)

    criterion = build_criterion(cfg.get("loss", {}), stage=stage)

    trainer = Trainer(
        model=model,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        output_dir=args.output_dir,
        stage=stage,
        device=args.device,
    )

    if args.resume:
        print(f"[train] Resuming: {args.resume}")
        trainer.load_checkpoint(args.resume)

    trainer.train()


if __name__ == "__main__":
    main()

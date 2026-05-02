from __future__ import annotations

import argparse

import torch

from datasets import build_dataloader
from engine import evaluate
from models import DentalRTDETRv2
from utils import load_yaml


def parse_args():
    p = argparse.ArgumentParser("Dental RT-DETRv2 evaluation")
    p.add_argument("--config", required=True, help="Stage training YAML")
    p.add_argument("--model-config", default=None, help="Model YAML override")
    p.add_argument("--checkpoint", required=True, help="Model checkpoint path")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--score-thresh", type=float, default=0.05)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_yaml(args.config)

    model_cfg_path = args.model_config or cfg.get("model_config")
    if not model_cfg_path:
        raise ValueError("Missing model config. Set --model-config or model_config in stage YAML.")
    model_cfg = load_yaml(model_cfg_path)

    stage = int(cfg["stage"])

    val_loader = build_dataloader(
        ann_file=cfg["val_ann"],
        img_dir=cfg["val_img_dir"],
        split="val",
        img_size=tuple(cfg.get("img_size", [1280, 640])),
        batch_size=int(cfg.get("batch_size", 2)),
        num_workers=int(cfg.get("num_workers", 4)),
        with_masks=stage >= 2,
        with_disease=stage == 3,
    )

    model = DentalRTDETRv2(model_cfg, stage=stage)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=False)
    model.to(args.device)

    metrics = evaluate(model, val_loader, torch.device(args.device), stage, score_thresh=args.score_thresh)
    print("\n=== Evaluation Metrics ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()

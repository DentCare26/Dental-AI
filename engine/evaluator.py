"""
Evaluation utilities for DentalRTDETRv2.
Computes COCO bbox metrics from model predictions.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from utils.box_ops import box_cxcywh_to_xyxy


@torch.no_grad()
def _postprocess_batch(
    outputs: dict,
    targets: list[dict],
    score_thresh: float = 0.05,
    max_dets: int = 300,
) -> list[dict]:
    """
    Convert model outputs to COCO detections.

    Returns list of dicts with keys:
        image_id, category_id, bbox, score
    bbox format is COCO xywh (absolute pixels).
    """
    pred_logits = outputs["pred_logits"].sigmoid()  # (B, Nq, C)
    pred_boxes  = outputs["pred_boxes"]             # (B, Nq, 4) cxcywh (0..1)

    dets = []
    B, Nq, C = pred_logits.shape
    for b in range(B):
        image_id = int(targets[b]["image_id"])

        # Each query contributes best class (like DETR)
        scores, labels = pred_logits[b].max(dim=-1)          # (Nq,)
        keep = scores > score_thresh
        if keep.sum() == 0:
            continue

        scores = scores[keep]
        labels = labels[keep]
        boxes  = pred_boxes[b][keep]

        # top-k
        if scores.numel() > max_dets:
            topk = torch.topk(scores, k=max_dets)
            idx = topk.indices
            scores = scores[idx]
            labels = labels[idx]
            boxes  = boxes[idx]

        # We need image size to denormalize
        if "orig_size" in targets[b]:
            H, W = targets[b]["orig_size"]
            if torch.is_tensor(H):
                H = int(H.item())
                W = int(W.item())
        else:
            # fallback to transformed shape stored in target if available
            if "size" in targets[b]:
                H, W = targets[b]["size"]
                if torch.is_tensor(H):
                    H = int(H.item())
                    W = int(W.item())
            else:
                # cannot denormalize reliably; skip
                continue

        boxes_xyxy = box_cxcywh_to_xyxy(boxes)
        boxes_xyxy[:, [0, 2]] *= W
        boxes_xyxy[:, [1, 3]] *= H
        boxes_xyxy[:, 0::2] = boxes_xyxy[:, 0::2].clamp(0, W - 1)
        boxes_xyxy[:, 1::2] = boxes_xyxy[:, 1::2].clamp(0, H - 1)

        # xyxy -> xywh
        xywh = boxes_xyxy.clone()
        xywh[:, 2] = xywh[:, 2] - xywh[:, 0]
        xywh[:, 3] = xywh[:, 3] - xywh[:, 1]

        for i in range(xywh.shape[0]):
            dets.append({
                "image_id": image_id,
                "category_id": int(labels[i].item()),
                "bbox": [float(v) for v in xywh[i].tolist()],
                "score": float(scores[i].item()),
            })

    return dets


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataloader,
    device: torch.device,
    stage: int,
    score_thresh: float = 0.05,
) -> dict[str, float]:
    """
    Evaluate model on COCO bbox metrics.

    Note:
      - Uses GT annotations from dataset COCO object.
      - Assumes category IDs in predictions align with GT category IDs.
    """
    model.eval()

    if not hasattr(dataloader.dataset, "coco"):
        return {"map50": 0.0, "map": 0.0}

    coco_gt: COCO = dataloader.dataset.coco
    all_dets = []

    for images, targets in dataloader:
        images = images.to(device, non_blocking=True)

        # Add image size hints for postprocess
        proc_targets = []
        for t in targets:
            nt = dict(t)
            if "size" not in nt:
                if torch.is_tensor(images):
                    _, _, H, W = images.shape
                    nt["size"] = (H, W)
            proc_targets.append(nt)

        outputs = model(images, targets=None)
        all_dets.extend(_postprocess_batch(outputs, proc_targets, score_thresh=score_thresh))

    if len(all_dets) == 0:
        return {"map50": 0.0, "map": 0.0}

    # pycocotools expects detections loaded from file or list
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(all_dets, f)
        det_path = f.name

    coco_dt = coco_gt.loadRes(det_path)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    # stats[0]=mAP@[0.5:0.95], stats[1]=mAP@0.5
    return {
        "map": float(coco_eval.stats[0]),
        "map50": float(coco_eval.stats[1]),
    }

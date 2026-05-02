"""Box utility functions."""

from __future__ import annotations
import torch


def box_cxcywh_to_xyxy(boxes: torch.Tensor) -> torch.Tensor:
    """Convert (cx, cy, w, h) → (x1, y1, x2, y2)."""
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)


def box_xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """Convert (x1, y1, x2, y2) → (cx, cy, w, h)."""
    x1, y1, x2, y2 = boxes.unbind(-1)
    return torch.stack([(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], dim=-1)


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Compute pairwise IoU between two sets of boxes in xyxy format.
    Args:
        boxes1: (N, 4)
        boxes2: (M, 4)
    Returns:
        iou: (N, M)
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])  # (N,M,2)
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])  # (N,M,2)
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]  # (N,M)

    union = area1[:, None] + area2[None, :] - inter
    return inter / (union + 1e-6)


def generalised_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """
    Generalised IoU (GIoU) between N×M pairs of boxes (xyxy format).
    Returns (N, M) tensor.
    """
    iou = box_iou(boxes1, boxes2)

    lt_enc = torch.min(boxes1[:, None, :2], boxes2[None, :, :2])
    rb_enc = torch.max(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh_enc = (rb_enc - lt_enc).clamp(min=0)
    enc_area = wh_enc[:, :, 0] * wh_enc[:, :, 1]

    area1   = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2   = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    union   = area1[:, None] + area2[None, :] - box_iou(boxes1, boxes2) * (area1[:, None] + area2[None, :] - box_iou(boxes1, boxes2))

    # Re-compute clean union
    lt2  = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb2  = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh2  = (rb2 - lt2).clamp(min=0)
    inter = wh2[..., 0] * wh2[..., 1]
    union2 = area1[:, None] + area2[None, :] - inter
    giou = inter / (union2 + 1e-6) - (enc_area - union2) / (enc_area + 1e-6)
    return giou

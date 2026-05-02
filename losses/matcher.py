"""
Hungarian Matcher for RT-DETRv2.
Matches predicted queries to ground-truth objects using:
  - Focal classification cost
  - L1 box regression cost
  - GIoU cost (generalised IoU)
"""

from __future__ import annotations

import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment

from utils.box_ops import box_cxcywh_to_xyxy, generalised_box_iou


class HungarianMatcher(nn.Module):
    """
    Args:
        cost_class (float):  weight for focal classification cost
        cost_bbox  (float):  weight for L1 bounding box cost
        cost_giou  (float):  weight for GIoU cost
        alpha      (float):  focal loss alpha
        gamma      (float):  focal loss gamma
    """

    def __init__(
        self,
        cost_class: float = 2.0,
        cost_bbox:  float = 5.0,
        cost_giou:  float = 2.0,
        alpha:  float = 0.25,
        gamma:  float = 2.0,
    ):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox  = cost_bbox
        self.cost_giou  = cost_giou
        self.alpha = alpha
        self.gamma = gamma

    @torch.no_grad()
    def forward(
        self,
        pred_logits: torch.Tensor,  # (B, Nq, C)
        pred_boxes:  torch.Tensor,  # (B, Nq, 4)  cxcywh normalised
        targets:     list[dict],
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """
        Returns:
            List of (row_idx, col_idx) index pairs per batch item.
        """
        B, Nq, C = pred_logits.shape
        indices = []

        for b in range(B):
            tgt_boxes  = targets[b]["boxes"]    # (M, 4)
            tgt_labels = targets[b]["labels"]   # (M,)
            M = len(tgt_boxes)

            if M == 0:
                indices.append((
                    torch.zeros(0, dtype=torch.long),
                    torch.zeros(0, dtype=torch.long),
                ))
                continue

            # ── Classification cost (focal) ────────────────────────────────
            logits = pred_logits[b]                             # (Nq, C)
            prob   = logits.sigmoid()                           # (Nq, C)
            # Focal weights
            neg_cost_cls = (1 - self.alpha) * (prob **       self.gamma) * (-(1 - prob + 1e-8).log())
            pos_cost_cls =       self.alpha  * ((1 - prob) ** self.gamma) * (-(prob + 1e-8).log())
            # cost_class: (Nq, M)
            cost_class = (
                pos_cost_cls[:, tgt_labels] - neg_cost_cls[:, tgt_labels]
            )

            # ── L1 box cost ────────────────────────────────────────────────
            pboxes   = pred_boxes[b]                            # (Nq, 4)
            gboxes   = tgt_boxes.to(pboxes.device)             # (M, 4)
            cost_bbox = torch.cdist(pboxes, gboxes, p=1)       # (Nq, M)

            # ── GIoU cost ──────────────────────────────────────────────────
            pred_xyxy = box_cxcywh_to_xyxy(pboxes)            # (Nq, 4)
            gt_xyxy   = box_cxcywh_to_xyxy(gboxes)            # (M, 4)
            cost_giou = -generalised_box_iou(pred_xyxy, gt_xyxy)  # (Nq, M)

            # ── Total cost matrix ──────────────────────────────────────────
            C_mat = (
                self.cost_class * cost_class
                + self.cost_bbox  * cost_bbox
                + self.cost_giou  * cost_giou
            ).cpu()

            row_idx, col_idx = linear_sum_assignment(C_mat.numpy())
            indices.append((
                torch.as_tensor(row_idx, dtype=torch.long),
                torch.as_tensor(col_idx, dtype=torch.long),
            ))

        return indices

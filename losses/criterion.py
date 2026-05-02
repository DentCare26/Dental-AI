"""
Multi-task loss criterion for DentalRTDETRv2.

Total loss:
  L = λ₁·L_cls + λ₂·L_bbox + λ₃·L_giou + λ₄·L_mask + λ₅·L_disease + λ₆·L_dn

where L_dn is the CDN denoising loss (same structure applied to denoising queries).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.box_ops import box_cxcywh_to_xyxy, generalised_box_iou
from .matcher import HungarianMatcher


def sigmoid_focal_loss(
    inputs: torch.Tensor,   # (N, C)
    targets: torch.Tensor,  # (N,) class indices  OR  (N, C) one-hot
    alpha: float = 0.25,
    gamma: float = 2.0,
    reduction: str = "sum",
) -> torch.Tensor:
    """Sigmoid focal loss."""
    N, C = inputs.shape
    if targets.dim() == 1:
        # Convert to one-hot
        t = torch.zeros_like(inputs)
        t.scatter_(1, targets.unsqueeze(1), 1)
        targets = t

    p    = inputs.sigmoid()
    ce   = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t  = p * targets + (1 - p) * (1 - targets)
    loss = ce * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss    = alpha_t * loss

    if reduction == "sum":
        return loss.sum()
    elif reduction == "mean":
        return loss.mean()
    return loss


def dice_loss(
    inputs: torch.Tensor,   # (N, H, W)  logits
    targets: torch.Tensor,  # (N, H, W)  binary
) -> torch.Tensor:
    inputs  = inputs.sigmoid().flatten(1)
    targets = targets.float().flatten(1)
    num = (2 * (inputs * targets)).sum(1)
    den = inputs.sum(1) + targets.sum(1) + 1e-6
    return (1 - num / den).mean()


class DentalCriterion(nn.Module):
    """
    Args:
        num_classes:     detection classes (quadrant / tooth / disease)
        matcher:         HungarianMatcher
        weight_dict:     loss weight for each component
        stage:           1 / 2 / 3
        eos_coef:        no-object class weight
    """

    def __init__(
        self,
        num_classes: int,
        matcher: HungarianMatcher,
        weight_dict: dict[str, float] | None = None,
        stage: int = 2,
        eos_coef: float = 0.1,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ):
        super().__init__()
        self.num_classes  = num_classes
        self.matcher      = matcher
        self.stage        = stage
        self.eos_coef     = eos_coef
        self.focal_alpha  = focal_alpha
        self.focal_gamma  = focal_gamma

        self.weight_dict  = weight_dict or {
            "loss_cls":     2.0,
            "loss_bbox":    5.0,
            "loss_giou":    2.0,
            "loss_mask":    1.0,
            "loss_dice":    1.0,
            "loss_disease": 1.0,
            "loss_dn":      1.0,
        }

    # ─────────────────────────────────────────────────────────────────────────
    def forward(self, outputs: dict, targets: list[dict]) -> dict[str, torch.Tensor]:
        # Match predictions to GT
        indices = self.matcher(
            outputs["pred_logits"], outputs["pred_boxes"], targets
        )

        losses: dict[str, torch.Tensor] = {}

        # ── Detection losses ──────────────────────────────────────────────────
        losses.update(self._loss_cls(outputs, targets, indices))
        losses.update(self._loss_boxes(outputs, targets, indices))

        # ── Auxiliary decoder layer losses ────────────────────────────────────
        for i, aux in enumerate(outputs.get("aux_outputs", [])):
            aux_indices = self.matcher(aux["pred_logits"], aux["pred_boxes"], targets)
            cls_l  = self._loss_cls(aux, targets, aux_indices)
            box_l  = self._loss_boxes(aux, targets, aux_indices)
            losses.update({f"{k}_aux{i}": v for k, v in {**cls_l, **box_l}.items()})

        # ── Segmentation ──────────────────────────────────────────────────────
        if "pred_masks" in outputs and self.stage >= 2:
            losses.update(self._loss_masks(outputs, targets, indices))

        # ── Disease ───────────────────────────────────────────────────────────
        if "pred_disease" in outputs and self.stage == 3:
            losses.update(self._loss_disease(outputs, targets, indices))

        # ── Denoising (CDN) loss ──────────────────────────────────────────────
        if "dn_meta" in outputs:
            losses.update(self._loss_dn(outputs, targets))

        # Weighted sum
        total = sum(
            self.weight_dict.get(k.split("_aux")[0], 1.0) * v
            for k, v in losses.items()
        )
        losses["loss_total"] = total
        return losses

    # ─────────────────────────────────────────────────────────────────────────
    def _loss_cls(
        self,
        outputs: dict,
        targets: list[dict],
        indices: list[tuple],
    ) -> dict:
        logits = outputs["pred_logits"]   # (B, Nq, C)
        B, Nq, C = logits.shape

        # Build target tensor: all no-object initially
        tgt_cls = torch.full((B, Nq), C, dtype=torch.long, device=logits.device)
        for b, (row, col) in enumerate(indices):
            if row.numel():
                tgt_cls[b, row] = targets[b]["labels"][col]

        # one-hot for focal loss — no-object class handled via focal background
        one_hot = torch.zeros(B, Nq, C + 1, device=logits.device)
        one_hot.scatter_(2, tgt_cls.unsqueeze(2), 1)
        one_hot = one_hot[:, :, :C]  # exclude no-object column

        loss = sigmoid_focal_loss(
            logits.flatten(0, 1),
            one_hot.flatten(0, 1),
            self.focal_alpha, self.focal_gamma,
        ) / B
        return {"loss_cls": loss}

    def _loss_boxes(
        self,
        outputs: dict,
        targets: list[dict],
        indices: list[tuple],
    ) -> dict:
        pred_boxes = outputs["pred_boxes"]   # (B, Nq, 4)
        device = pred_boxes.device
        num_boxes = sum(len(t["boxes"]) for t in targets) + 1e-6

        loss_bbox = torch.tensor(0.0, device=device)
        loss_giou = torch.tensor(0.0, device=device)

        for b, (row, col) in enumerate(indices):
            if row.numel() == 0:
                continue
            p_boxes = pred_boxes[b][row]                           # (M, 4)
            g_boxes = targets[b]["boxes"][col].to(device)

            loss_bbox = loss_bbox + F.l1_loss(p_boxes, g_boxes, reduction="sum")

            p_xyxy = box_cxcywh_to_xyxy(p_boxes)
            g_xyxy = box_cxcywh_to_xyxy(g_boxes)
            giou   = torch.diag(generalised_box_iou(p_xyxy, g_xyxy))
            loss_giou = loss_giou + (1 - giou).sum()

        return {
            "loss_bbox": loss_bbox / num_boxes,
            "loss_giou": loss_giou / num_boxes,
        }

    def _loss_masks(
        self,
        outputs: dict,
        targets: list[dict],
        indices: list[tuple],
    ) -> dict:
        pred_masks = outputs["pred_masks"]   # (B, Nq, H, W)
        device = pred_masks.device
        loss_mask = torch.tensor(0.0, device=device)
        loss_dice = torch.tensor(0.0, device=device)
        count = 0

        for b, (row, col) in enumerate(indices):
            if row.numel() == 0 or "masks" not in targets[b]:
                continue
            p_mask = pred_masks[b][row]                            # (M, H, W)
            g_mask = targets[b]["masks"][col].to(device).float()

            # Resize GT masks to prediction resolution
            _, pH, pW = p_mask.shape
            if g_mask.shape[-2:] != (pH, pW):
                g_mask = F.interpolate(
                    g_mask.unsqueeze(1), size=(pH, pW), mode="nearest"
                ).squeeze(1)

            loss_mask = loss_mask + F.binary_cross_entropy_with_logits(
                p_mask, g_mask, reduction="sum"
            )
            loss_dice = loss_dice + dice_loss(p_mask, g_mask) * row.numel()
            count += row.numel()

        n = max(count, 1)
        return {"loss_mask": loss_mask / n, "loss_dice": loss_dice / n}

    def _loss_disease(
        self,
        outputs: dict,
        targets: list[dict],
        indices: list[tuple],
    ) -> dict:
        pred_dis = outputs["pred_disease"]   # (B, Nq, D)
        device   = pred_dis.device
        loss     = torch.tensor(0.0, device=device)
        count    = 0

        for b, (row, col) in enumerate(indices):
            if row.numel() == 0 or "disease" not in targets[b]:
                continue
            p = pred_dis[b][row]
            g = targets[b]["disease"][col].to(device)
            loss  = loss + F.cross_entropy(p, g, reduction="sum")
            count += row.numel()

        return {"loss_disease": loss / max(count, 1)}

    def _loss_dn(self, outputs: dict, targets: list[dict]) -> dict:
        """CDN denoising loss on the denoising group predictions."""
        dn_meta   = outputs["dn_meta"]
        dn_logits = outputs["dn_logits"]   # (B, num_dn, C)
        dn_boxes  = outputs["dn_boxes"]    # (B, num_dn, 4)

        B      = dn_logits.size(0)
        max_gt = dn_meta["max_gt"]
        dn_num = dn_meta["dn_num"]
        device = dn_logits.device

        loss_cls  = torch.tensor(0.0, device=device)
        loss_bbox = torch.tensor(0.0, device=device)
        loss_giou = torch.tensor(0.0, device=device)
        count     = 0

        for b in range(B):
            gt_boxes  = targets[b]["boxes"].to(device)    # (M, 4)
            gt_labels = targets[b]["labels"].to(device)   # (M,)
            M = len(gt_boxes)
            if M == 0:
                continue

            # DN group indices for this batch item
            for g in range(dn_num):
                start = g * 2 * max_gt
                # Positive group
                pos_s = start
                pos_e = pos_s + M
                # Negative group
                neg_s = start + max_gt
                neg_e = neg_s + M

                for s, e, is_pos in [(pos_s, pos_e, True), (neg_s, neg_e, False)]:
                    p_log = dn_logits[b, s:e]   # (M, C)
                    p_box = dn_boxes[b,  s:e]   # (M, 4)
                    if is_pos:
                        one_hot = torch.zeros_like(p_log)
                        one_hot.scatter_(1, gt_labels.unsqueeze(1), 1)
                        loss_cls  = loss_cls  + sigmoid_focal_loss(p_log, one_hot, reduction="sum")
                        loss_bbox = loss_bbox + F.l1_loss(p_box, gt_boxes, reduction="sum")
                        p_xyxy = box_cxcywh_to_xyxy(p_box)
                        g_xyxy = box_cxcywh_to_xyxy(gt_boxes)
                        loss_giou = loss_giou + (1 - torch.diag(generalised_box_iou(p_xyxy, g_xyxy))).sum()
                        count += M

        n = max(count, 1)
        return {
            "loss_dn_cls":  loss_cls  / (n * dn_num * 2),
            "loss_dn_bbox": loss_bbox / (n * dn_num * 2),
            "loss_dn_giou": loss_giou / (n * dn_num * 2),
        }


def build_criterion(cfg: dict, stage: int = 2) -> DentalCriterion:
    from models.dental_rtdetrv2 import QUADRANT_CLASSES, TOOTH_CLASSES

    num_classes = QUADRANT_CLASSES if stage == 1 else TOOTH_CLASSES
    matcher = HungarianMatcher(
        cost_class=cfg.get("cost_class", 2.0),
        cost_bbox =cfg.get("cost_bbox",  5.0),
        cost_giou =cfg.get("cost_giou",  2.0),
    )
    return DentalCriterion(
        num_classes=num_classes,
        matcher=matcher,
        weight_dict=cfg.get("weight_dict"),
        stage=stage,
        eos_coef=cfg.get("eos_coef", 0.1),
    )

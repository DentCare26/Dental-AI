"""
DentalRTDETRv2 — Full assembled multi-task model.

Tasks (controlled by config / training stage):
  1. Quadrant detection            (4 classes)
  2. Tooth detection + FDI number  (33 classes: 1–32 + background, or 0–31 FDI)
  3. Dental disease classification  (5 classes: healthy, caries, periapical,
                                      deep caries, other)
  4. Tooth instance segmentation    (binary mask per predicted tooth box)

Architecture:
  Backbone:  Swin-L  (ImageNet-22K)
  Neck:      Hybrid Encoder (AIFI + CCFM)
  Decoder:   RT-DETRv2 (6 layers, CDN denoising, IoU-aware query selection)
  Seg head:  Lightweight kernel × pixel branch
  Dis head:  2-layer MLP on top of tooth query embeddings (stage 3 only)
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .backbone.swin_transformer import build_backbone
from .neck.hybrid_encoder import build_encoder
from .decoder.rtdetrv2_decoder import build_decoder
from .heads.segmentation_head import MaskHead, DetectionHead


# ─────────────────────────────────────────────
# Dental task constants
# ─────────────────────────────────────────────
QUADRANT_CLASSES   = 4          # Q1, Q2, Q3, Q4
TOOTH_CLASSES      = 32         # FDI 11–48 encoded to 0-based index
DISEASE_CLASSES    = 5          # healthy, caries, periapical, deep caries, other

# Disease index mapping (DENTEX label scheme)
DISEASE_NAMES = ["Healthy", "Caries", "PeriapicalLesion", "DeepCaries", "Other"]

# FDI notation helpers  (two-digit: quadrant × 10 + position)
FDI_LABELS = [q * 10 + p for q in range(1, 5) for p in range(1, 9)]  # 18 teeth × 4 quad
# → [11,12,...,18, 21,...,28, 31,...,38, 41,...,48]


class DentalRTDETRv2(nn.Module):
    """
    Multi-task dental panoramic X-ray detector.

    Args:
        cfg (dict): model configuration dict (see configs/model/)
        stage (int): 1 = quadrant, 2 = tooth+seg, 3 = disease
    """

    def __init__(self, cfg: dict, stage: int = 2):
        super().__init__()
        self.stage = stage
        self.cfg   = cfg

        # ── Backbone ──────────────────────────────────────────
        self.backbone = build_backbone(cfg.get("backbone", {}))

        # ── Neck ──────────────────────────────────────────────
        neck_cfg = cfg.get("neck", {})
        self.neck = build_encoder(neck_cfg, in_channels=self.backbone.out_channels)

        hidden_dim = neck_cfg.get("hidden_dim", 256)

        # ── Decoder ───────────────────────────────────────────
        dec_cfg = cfg.get("decoder", {})
        dec_cfg["hidden_dim"] = hidden_dim

        if stage == 1:
            num_det_classes = QUADRANT_CLASSES
        else:
            num_det_classes = TOOTH_CLASSES

        self.decoder = build_decoder(dec_cfg, num_classes=num_det_classes)

        # ── Segmentation head (stage 2 & 3) ───────────────────
        self.mask_head: MaskHead | None = None
        if stage >= 2:
            self.mask_head = MaskHead(
                hidden_dim=hidden_dim,
                mask_dim=cfg.get("mask_dim", 32),
                num_convs=cfg.get("mask_num_convs", 3),
            )

        # ── Disease head (stage 3 only) ────────────────────────
        self.disease_head: DetectionHead | None = None
        if stage == 3:
            self.disease_head = DetectionHead(
                hidden_dim=hidden_dim,
                num_disease_classes=DISEASE_CLASSES,
            )

        # ── Freeze strategy per stage ─────────────────────────
        self._apply_stage_freezing(stage)

    # ──────────────────────────────────────────────────────────
    def _apply_stage_freezing(self, stage: int) -> None:
        """Freeze parts of the network depending on training stage."""
        if stage == 1:
            # Train everything from scratch (backbone partially frozen via config)
            pass
        elif stage == 2:
            # Freeze backbone, keep neck + decoder trainable
            for p in self.backbone.parameters():
                p.requires_grad = False
        elif stage == 3:
            # Freeze backbone + neck, train only decoder & disease head
            for p in self.backbone.parameters():
                p.requires_grad = False
            for p in self.neck.parameters():
                p.requires_grad = False

    # ──────────────────────────────────────────────────────────
    def forward(
        self,
        images: torch.Tensor,                # (B, 3, H, W)
        targets: list[dict] | None = None,   # training ground truth
    ) -> dict:
        """
        Returns:
            During training:
                {
                  'pred_logits':  (B, Nq, num_det_classes),
                  'pred_boxes':   (B, Nq, 4),   cxcywh normalised
                  'pred_masks':   (B, Nq, H3, W3),   [stage ≥ 2]
                  'pred_disease': (B, Nq, 5),          [stage == 3]
                  'aux_outputs':  [...],
                  'dn_meta':      {...},
                  'dn_logits':    ...,
                  'dn_boxes':     ...,
                }
            During inference:
                same without 'dn_*' keys
        """
        # 1. Backbone
        features = self.backbone(images)   # [C3, C4, C5]

        # 2. Neck
        features = self.neck(features)     # [P3, P4, P5]

        # 3. Decoder
        decoder_out = self.decoder(features, targets)

        # 4. Segmentation (stage ≥ 2)
        if self.mask_head is not None:
            # We need the raw query feature vectors (last layer output).
            # The decoder exposes them through 'pred_boxes' gradients;
            # we attach a hook to capture the last tgt tensor.
            # For now, we re-derive from P3 and the final queries via a simple path.
            # (A cleaner approach: expose 'query_feats' from decoder — done below)
            query_feats = decoder_out.get("query_feats")
            if query_feats is not None:
                masks = self.mask_head(query_feats, features[0])          # P3
                decoder_out["pred_masks"] = masks

        # 5. Disease head (stage 3)
        if self.disease_head is not None:
            query_feats = decoder_out.get("query_feats")
            if query_feats is not None:
                decoder_out["pred_disease"] = self.disease_head(query_feats)

        return decoder_out

    # ──────────────────────────────────────────────────────────
    @classmethod
    def from_config(cls, cfg: dict, stage: int = 2) -> "DentalRTDETRv2":
        return cls(cfg, stage=stage)

    def load_stage_weights(self, ckpt_path: str, strict: bool = False) -> None:
        """Load a checkpoint, ignoring head mismatches when advancing stages."""
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        state = ckpt.get("model", ckpt)
        missing, unexpected = self.load_state_dict(state, strict=strict)
        if missing:
            print(f"[DentalRTDETRv2] Missing keys ({len(missing)}): {missing[:5]}...")
        if unexpected:
            print(f"[DentalRTDETRv2] Unexpected keys ({len(unexpected)}): {unexpected[:5]}...")

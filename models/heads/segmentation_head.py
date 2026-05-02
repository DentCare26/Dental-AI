"""
Lightweight instance segmentation head.
Takes per-object query embeddings + P3 feature map and produces binary masks.
Architecture inspired by Mask2Former's lightweight mask branch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskHead(nn.Module):
    """
    Per-instance mask prediction head.

    Workflow:
      1. Project query embeddings → mask kernels  (num_queries × mask_dim)
      2. Project P3 feature map → pixel embeddings (mask_dim × H × W)
      3. mask = sigmoid(kernel @ pixel_embed)

    Args:
        hidden_dim:  decoder hidden dimension (e.g. 256)
        mask_dim:    dimension of mask kernels (default 32)
        num_convs:   number of conv layers on the pixel branch
    """

    def __init__(self, hidden_dim: int = 256, mask_dim: int = 32, num_convs: int = 3):
        super().__init__()

        # Kernel branch: query → mask_dim kernel vector
        self.kernel_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, mask_dim),
        )

        # Pixel branch: P3 feature map → mask_dim embedding map
        pixel_convs = []
        in_ch = hidden_dim
        for i in range(num_convs):
            out_ch = mask_dim if i == num_convs - 1 else hidden_dim
            pixel_convs += [
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                nn.GroupNorm(min(32, out_ch // 2 or 1), out_ch) if out_ch > 1 else nn.Identity(),
                nn.ReLU(inplace=True) if i < num_convs - 1 else nn.Identity(),
            ]
            in_ch = out_ch
        self.pixel_proj = nn.Sequential(*pixel_convs)

    def forward(
        self,
        query_feats: torch.Tensor,   # (B, Nq, hidden_dim)   — last decoder layer output
        p3_feat: torch.Tensor,       # (B, hidden_dim, H3, W3)
    ) -> torch.Tensor:
        """
        Returns:
            masks: (B, Nq, H3, W3)  logits (before sigmoid)
        """
        B, Nq, _ = query_feats.shape
        _, _, H, W = p3_feat.shape

        # Mask kernels: (B, Nq, mask_dim)
        kernels = self.kernel_proj(query_feats)

        # Pixel embeddings: (B, mask_dim, H, W)
        pixel_emb = self.pixel_proj(p3_feat)

        # Batched dot-product: (B, Nq, H*W) → (B, Nq, H, W)
        pix_flat = pixel_emb.view(B, -1, H * W)         # (B, mask_dim, H*W)
        masks = torch.bmm(kernels, pix_flat)             # (B, Nq, H*W)
        return masks.view(B, Nq, H, W)


class DetectionHead(nn.Module):
    """
    Wraps the per-layer classification and box regression heads already inside
    the decoder.  This class is a pass-through for the disease sub-classification
    when running Stage 3 training (adds a disease branch on top of tooth queries).
    """

    def __init__(self, hidden_dim: int, num_disease_classes: int):
        super().__init__()
        self.disease_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_disease_classes),
        )

    def forward(self, query_feats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            query_feats: (B, Nq, hidden_dim)
        Returns:
            disease_logits: (B, Nq, num_disease_classes)
        """
        return self.disease_head(query_feats)

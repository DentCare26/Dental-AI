"""
Swin Transformer backbone wrapper for RT-DETRv2.
Uses timm's Swin-L pretrained on ImageNet-22K.
Returns multi-scale features [C3, C4, C5].
"""

import torch
import torch.nn as nn
from timm import create_model
from timm.models.swin_transformer import SwinTransformer


class SwinLBackbone(nn.Module):
    """
    Swin Transformer Large backbone.
    Output channels: C3=384, C4=768, C5=1536  (for Swin-L)
    """

    OUT_CHANNELS = {
        "swin_large_patch4_window12_384": [192, 384, 768, 1536],
        "swin_large_patch4_window7_224":  [192, 384, 768, 1536],
        "swin_base_patch4_window12_384":  [128, 256, 512, 1024],
        "swin_small_patch4_window7_224":  [96,  192, 384, 768],
    }

    def __init__(
        self,
        model_name: str = "swin_large_patch4_window12_384",
        pretrained: bool = True,
        out_indices: tuple = (1, 2, 3),   # C3, C4, C5
        frozen_stages: int = 1,
    ):
        super().__init__()
        self.model_name = model_name
        self.out_indices = out_indices

        self.model: SwinTransformer = create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=out_indices,
        )

        all_channels = self.OUT_CHANNELS[model_name]
        self.out_channels = [all_channels[i] for i in out_indices]

        self._freeze_stages(frozen_stages)

    def _freeze_stages(self, num_stages: int) -> None:
        if num_stages < 0:
            return
        # Freeze patch embedding and positional encoding
        for param in self.model.patch_embed.parameters():
            param.requires_grad = False
        if hasattr(self.model, "absolute_pos_embed"):
            self.model.absolute_pos_embed.requires_grad = False

        for i in range(min(num_stages, len(self.model.layers))):
            for param in self.model.layers[i].parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """
        Args:
            x: (B, 3, H, W)  — H,W must be divisible by 32
        Returns:
            List of feature maps [C3, C4, C5] in (B, C, H', W') format
            (timm features_only returns BHWC; we permute to BCHW)
        """
        feats = self.model(x)  # list of BHWC tensors
        # Convert BHWC → BCHW
        return [f.permute(0, 3, 1, 2).contiguous() for f in feats]


def build_backbone(cfg) -> SwinLBackbone:
    return SwinLBackbone(
        model_name=cfg.get("model_name", "swin_large_patch4_window12_384"),
        pretrained=cfg.get("pretrained", True),
        out_indices=tuple(cfg.get("out_indices", [1, 2, 3])),
        frozen_stages=cfg.get("frozen_stages", 1),
    )

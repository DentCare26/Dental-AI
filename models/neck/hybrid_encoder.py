"""
Hybrid Encoder (neck) for RT-DETRv2.
Architecture:
  1. Channel projection (1x1 conv) to align all feature map channels to hidden_dim
  2. Intra-scale deformable attention transformer (AIFI) on the highest-res scale
  3. Cross-scale feature fusion with RepConv + top-down / bottom-up path (CCFM)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNormAct(nn.Sequential):
    def __init__(self, in_ch, out_ch, k=1, s=1, p=0, g=1, act=True):
        layers = [
            nn.Conv2d(in_ch, out_ch, k, s, p, groups=g, bias=False),
            nn.BatchNorm2d(out_ch),
        ]
        if act:
            layers.append(nn.GELU())
        super().__init__(*layers)


class RepConv(nn.Module):
    """Re-parameterizable conv block (inference merges branches into single conv)."""

    def __init__(self, in_ch, out_ch, k=3, s=1):
        super().__init__()
        p = k // 2
        self.conv3 = ConvNormAct(in_ch, out_ch, k, s, p, act=False)
        self.conv1 = ConvNormAct(in_ch, out_ch, 1, s, 0, act=False) if in_ch != out_ch or s != 1 else None
        self.identity = nn.BatchNorm2d(in_ch) if in_ch == out_ch and s == 1 else None
        self.act = nn.GELU()

    def forward(self, x):
        out = self.conv3(x)
        if self.conv1 is not None:
            out = out + self.conv1(x)
        if self.identity is not None:
            out = out + self.identity(x)
        return self.act(out)


class AIFI(nn.Module):
    """
    Attention-based Intra-scale Feature Interaction.
    A transformer encoder applied to a single flattened feature map.
    """

    def __init__(self, hidden_dim: int, num_heads: int = 8, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)
        Returns:
            (B, C, H, W)
        """
        B, C, H, W = x.shape
        seq = x.flatten(2).permute(0, 2, 1)        # (B, H*W, C)
        seq = self.encoder(seq)
        return seq.permute(0, 2, 1).reshape(B, C, H, W)


class HybridEncoder(nn.Module):
    """
    RT-DETRv2 Hybrid Encoder.
    Projects multi-scale backbone features → common hidden_dim,
    applies AIFI on C5, then CCFM for cross-scale fusion.

    Args:
        in_channels: list of backbone output channels, e.g. [384, 768, 1536]
        hidden_dim:  common channel dim after projection, default 256
        num_heads:   attention heads in AIFI
        num_aifi_layers: number of transformer layers in AIFI
    """

    def __init__(
        self,
        in_channels: list[int],
        hidden_dim: int = 256,
        num_heads: int = 8,
        num_aifi_layers: int = 1,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        num_scales = len(in_channels)

        # 1x1 channel projections
        self.input_proj = nn.ModuleList([
            ConvNormAct(in_ch, hidden_dim, k=1) for in_ch in in_channels
        ])

        # AIFI on the last (coarsest) scale
        self.aifi = AIFI(hidden_dim, num_heads, num_aifi_layers)

        # Top-down path (FPN-like)
        self.td_convs = nn.ModuleList([
            RepConv(hidden_dim, hidden_dim) for _ in range(num_scales - 1)
        ])
        # Bottom-up path (PAN-like)
        self.bu_convs = nn.ModuleList([
            nn.Sequential(
                ConvNormAct(hidden_dim, hidden_dim, k=3, s=2, p=1),
                RepConv(hidden_dim, hidden_dim),
            )
            for _ in range(num_scales - 1)
        ])

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Args:
            features: [C3, C4, C5], each (B, Ci, Hi, Wi)
        Returns:
            fused: [P3, P4, P5] all with hidden_dim channels
        """
        projected = [proj(f) for proj, f in zip(self.input_proj, features)]

        # Apply AIFI on coarsest scale
        projected[-1] = self.aifi(projected[-1])

        # Top-down: C5→C4→C3
        td = [projected[-1]]
        for i in range(len(projected) - 2, -1, -1):
            upsampled = F.interpolate(td[-1], size=projected[i].shape[2:], mode="nearest")
            merged = projected[i] + upsampled
            td.append(self.td_convs[len(projected) - 2 - i](merged))
        td = list(reversed(td))   # [P3', P4', P5']

        # Bottom-up: P3'→P4'→P5'
        bu = [td[0]]
        for i in range(1, len(td)):
            downsampled = self.bu_convs[i - 1](bu[-1])
            merged = td[i] + downsampled
            bu.append(merged)

        return bu   # [P3, P4, P5]


def build_encoder(cfg, in_channels: list[int]) -> HybridEncoder:
    return HybridEncoder(
        in_channels=in_channels,
        hidden_dim=cfg.get("hidden_dim", 256),
        num_heads=cfg.get("num_heads", 8),
        num_aifi_layers=cfg.get("num_aifi_layers", 1),
    )

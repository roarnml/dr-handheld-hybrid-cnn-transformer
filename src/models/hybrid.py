"""The proposed model: quality-aware, explainable, lightweight hybrid
CNN–Transformer for 5-grade diabetic retinopathy grading.

Pipeline (Section 3.2.1 of the paper):
    image (3x384x384)
      -> MobileNetV3-Small stem            -> local features (16x16xC)
      -> projector                         -> C-dim tokens
      -> ShiftedWindowTransformer (depth D)
      -> cross-attention fusion (CNN features query, Transformer tokens key/value)
      -> layer norm + linear head          -> 5 logits
      -> (optional) quality head           -> gradability logit

Everything is one model so Multi-Scale Grad-CAM can hook the stem and the
fusion layer as required by the paper.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .swin import ShiftedWindowTransformer


class CrossAttentionFusion(nn.Module):
    """F_Fusion = LayerNorm(F_CNN + Softmax(Q K^T / sqrt(d)) V).

    Q comes from the CNN stem features, K/V from the Transformer tokens.
    """

    def __init__(self, dim: int, num_heads: int = 4, out_dim: int = 256):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, f_cnn: torch.Tensor, f_vit: torch.Tensor) -> torch.Tensor:
        B, Kq, C = f_cnn.shape
        Kv = f_vit.shape[1]
        H = self.num_heads
        D = self.head_dim
        q = self.q_proj(f_cnn).view(B, Kq, H, D).transpose(1, 2)   # B,H,Kq,D
        k = self.k_proj(f_vit).view(B, Kv, H, D).transpose(1, 2)
        v = self.v_proj(f_vit).view(B, Kv, H, D).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, Kq, C)
        out = self.out_proj(out)
        return self.norm(out + f_cnn)


def _conv1x1(in_c: int, out_c: int) -> nn.Conv2d:
    return nn.Conv2d(in_c, out_c, 1, bias=False)


class DRHybridNet(nn.Module):
    def __init__(
        self,
        backbone: str = "mobilenetv3_small_100",
        pretrained: bool = True,
        num_classes: int = 5,
        transformer_depth: int = 2,
        transformer_heads: int = 4,
        window_size: int = 7,
        drop_path: float = 0.1,
        fusion_dim: int = 256,
        with_quality_head: bool = True,
    ):
        super().__init__()
        import timm

        self.backbone_name = backbone
        self.num_classes = num_classes
        self.with_quality_head = with_quality_head

        self.backbone = timm.create_model(
            backbone, pretrained=pretrained, features_only=True, out_indices=[-1]
        )
        stem_ch = self.backbone.feature_info[-1]["num_chs"]

        self.projector = nn.Sequential(
            _conv1x1(stem_ch, fusion_dim),
            nn.BatchNorm2d(fusion_dim),
            nn.GELU(),
        )
        self.transformer = ShiftedWindowTransformer(
            dim=fusion_dim,
            depth=transformer_depth,
            num_heads=transformer_heads,
            window_size=window_size,
            drop_path=drop_path,
        )
        self.fusion = CrossAttentionFusion(fusion_dim, num_heads=transformer_heads, out_dim=fusion_dim)
        self.head = nn.Linear(fusion_dim, num_classes)
        if with_quality_head:
            self.quality_head = nn.Linear(fusion_dim, 1)

    def forward(self, x: torch.Tensor, return_quality: bool = False):
        feat = self.backbone(x)[-1]                 # (B, C, 16, 16) for 384 input
        proj = self.projector(feat)                 # (B, Cf, 16, 16)
        B, Cf, h, w = proj.shape
        tokens = proj.flatten(2).transpose(1, 2)    # (B, h*w, Cf)
        tokens = self.transformer(tokens)           # (B, h*w, Cf)
        fused = self.fusion(tokens, tokens)         # (B, h*w, Cf)
        pooled = fused.mean(dim=1)                  # (B, Cf)
        logits = self.head(pooled)                  # (B, num_classes)
        if return_quality:
            if not self.with_quality_head:
                raise RuntimeError("model built without a quality head")
            return logits, self.quality_head(pooled).squeeze(-1)
        return logits

    # ------------------------------------------------------------------
    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def count_params(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "million": round(total / 1e6, 3)}

"""Lightweight shifted-window Transformer block (Swin-style, 2D windows on a
square token grid).

Why this and not a plain nn.MultiheadAttention:
  - tokens live on a square grid (16x16 at 384x384 input) and we want local
    window attention with alternating shifted windows (W-MSA / SW-MSA), as in
    Section 3.2.2 of the paper;
  - cyclic shift + attention mask is the standard Swin trick and keeps it O(N).

Input/output: (B, K, C) with K = n*n tokens on a square grid.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    """Stochastic depth (per-sample)."""

    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.rand(shape, device=x.device) < keep
        return x.div(keep) * mask


class WindowAttention(nn.Module):
    """Multi-head self-attention over local windows with relative position bias."""

    def __init__(self, dim: int, num_heads: int, window_size: int):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.window_size = window_size
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.rel_bias = nn.Parameter(
            torch.zeros((2 * window_size - 1) ** 2, num_heads)
        )

    def _bias_table(self, device) -> torch.Tensor:
        ws = self.window_size
        coords = torch.arange(ws, device=device)
        grid = torch.stack(torch.meshgrid(coords, coords, indexing="ij")).flatten(1)
        rel = grid[:, :, None] - grid[:, None, :]          # 2, N, N
        rel = rel.permute(1, 2, 0).contiguous()
        rel[:, :, 0] += ws - 1
        rel[:, :, 1] += ws - 1
        rel[:, :, 0] *= 2 * ws - 1
        rel_idx = rel.sum(-1)                              # N, N
        bias = self.rel_bias[rel_idx]                      # N, N, heads
        return bias.permute(2, 0, 1)                       # heads, N, N

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, nW, ws*ws, C) — tokens already grouped per window."""
        B, nW, N, C = x.shape
        qkv = self.qkv(x).reshape(B, nW, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(3, 0, 1, 4, 2, 5)                # 3, B, nW, heads, N, d
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn + self._bias_table(x.device)[None, None]          # B,nW,H,N,N
        if mask is not None:
            attn = attn + mask[:, :, None, :, :]                      # 1,nW,1,N,N
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(2, 3).reshape(B, nW, N, C)
        return self.proj(out)


class SwinBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, window_size: int,
                 mlp_ratio: float = 4.0, drop_path: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, num_heads, window_size)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )
        self.drop_path = DropPath(drop_path)


class ShiftedWindowTransformer(nn.Module):
    """Chain of Swin blocks on a square token grid: (B, K, C), K = n*n.

    The grid is stored internally as (B, C, n, n) so the only transposes /
    rolls live here; the attention itself is (B, nW, N, C).
    """

    def __init__(
        self,
        dim: int,
        depth: int = 2,
        num_heads: int = 4,
        window_size: int = 7,
        mlp_ratio: float = 4.0,
        drop_path: float = 0.1,
    ):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.depth = depth
        self.blocks = nn.ModuleList(
            SwinBlock(dim, num_heads, window_size, mlp_ratio, drop_path)
            for _ in range(depth)
        )

    @staticmethod
    def _window_partition(x: torch.Tensor, ws: int):
        """x: (B, H, W, C) -> (B * nW, ws*ws, C)."""
        B, H, W, C = x.shape
        x = x.view(B, H // ws, ws, W // ws, ws, C)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        return x.view(-1, ws * ws, C)

    @staticmethod
    def _window_reverse(windows: torch.Tensor, ws: int, B: int, H: int, W: int):
        """(B * nW, ws*ws, C) -> (B, H, W, C)."""
        x = windows.view(B, H // ws, W // ws, ws, ws, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        return x.view(B, H, W, -1)

    @staticmethod
    def _attn_mask(H: int, W: int, ws: int, shift: int, device, dtype):
        """Mask regions that should not attend after the cyclic shift."""
        img_mask = torch.zeros((1, H, W, 1), device=device)
        h_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
        w_slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
        cnt = 0
        for hs in h_slices:
            for ws_ in w_slices:
                img_mask[:, hs, ws_, :] = cnt
                cnt += 1
        mw = img_mask.view(H // ws, ws, W // ws, ws, 1)
        mw = mw.permute(0, 2, 1, 3, 4).contiguous().view(-1, ws * ws)
        mask = mw.unsqueeze(1) - mw.unsqueeze(2)
        mask = mask.masked_fill(mask != 0, float(-100.0)).masked_fill(mask == 0, 0.0)
        return mask.unsqueeze(0).to(dtype)                 # 1, nW, H*W, W*H

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, K, C = x.shape
        orig_n = int(K ** 0.5)
        assert orig_n * orig_n == K, f"token count {K} is not a perfect square"
        n = orig_n
        ws = self.window_size
        # pad the grid so its side is divisible by the window size (e.g. 16 -> 21)
        pad = (ws - n % ws) % ws
        if pad:
            grid = x.view(B, n, n, C)
            grid = F.pad(grid, (0, 0, 0, pad, 0, pad))   # pads right and bottom
            n = n + pad
            x = grid.reshape(B, n * n, C)
        shift = ws // 2
        grid = x.view(B, n, n, C)
        for i, blk in enumerate(self.blocks):
            shortcut = grid
            h = blk.norm1(grid)
            if i % 2 == 1:
                h = torch.roll(h, shifts=(-shift, -shift), dims=(1, 2))
                mask = self._attn_mask(n, n, ws, shift, h.device, h.dtype)
            else:
                mask = None
            windows = self._window_partition(h, ws)        # (B*nW, ws*ws, C)
            nW = (n // ws) ** 2
            windows = windows.view(B, nW, ws * ws, C)
            windows = blk.attn(windows, mask)              # (B, nW, ws*ws, C)
            h = self._window_reverse(windows, ws, B, n, n)
            if i % 2 == 1:
                h = torch.roll(h, shifts=(shift, shift), dims=(1, 2))
            grid = shortcut + blk.drop_path(h)
            grid = grid + blk.drop_path(blk.mlp(blk.norm2(grid)))
        if pad:
            # drop the padded rows/cols — they only carried attention context
            out = grid[:, :orig_n, :orig_n, :]
            return out.reshape(B, K, C)
        return grid.reshape(B, K, C)

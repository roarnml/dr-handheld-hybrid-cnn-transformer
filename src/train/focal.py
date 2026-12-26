"""Multi-class focal loss (Lin et al., 2017) — used to counter the severe
class imbalance of DR grading (APTOS: 1805 / 370 / 999 / 193 / 295).

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

With alpha=None the class weight is 1 for every class. `alpha` may be a list
of per-class weights (length = num_classes).
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Sequence[float] | None = None,
        ignore_index: int = -100,
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """logits: (B, C), target: (B,) int64."""
        log_probs = F.log_softmax(logits, dim=-1)
        log_pt = log_probs.gather(1, target.clamp(min=0).unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        loss = -((1.0 - pt) ** self.gamma) * log_pt

        if self.alpha is not None:
            alpha = torch.as_tensor(self.alpha, dtype=logits.dtype, device=logits.device)
            loss = loss * alpha[target]

        mask = target != self.ignore_index
        loss = loss * mask.to(loss.dtype)
        denom = mask.sum().clamp(min=1)
        return loss.sum() / denom

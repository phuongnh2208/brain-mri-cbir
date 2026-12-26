"""Hàm mất mát cho Tác vụ B (Phân đoạn khối u não): BCEWithLogits + Soft Dice ở FP32."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BCEDiceLoss(nn.Module):
    """Kết hợp Binary Cross-Entropy (logits) và Soft Dice Loss tính bắt buộc ở FP32.

    Luôn tắt autocast và ép logits/targets sang float32 để tránh lỗi số học / underflow
    khi huấn luyện với AMP FP16.
    """

    def __init__(
        self,
        bce_weight: float = 1.0,
        dice_weight: float = 1.0,
        batch_level: bool = True,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.batch_level = bool(batch_level)
        self.eps = float(eps)

    def forward_with_components(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device_type = "cuda" if logits.is_cuda else "cpu"
        with torch.amp.autocast(device_type, enabled=False):
            logits_f = logits.float()
            targets_f = targets.float()
            if targets_f.shape != logits_f.shape:
                raise ValueError(f"Shape mismatch: logits={tuple(logits_f.shape)} vs targets={tuple(targets_f.shape)}")

            bce = F.binary_cross_entropy_with_logits(logits_f, targets_f)
            probs = torch.sigmoid(logits_f)

            if self.batch_level:
                inter = (probs * targets_f).sum()
                denom = probs.sum() + targets_f.sum()
                dice_score = (2.0 * inter + self.eps) / (denom + self.eps)
                dice_loss = 1.0 - dice_score
            else:
                dims = tuple(range(1, probs.ndim))
                inter = (probs * targets_f).sum(dim=dims)
                denom = probs.sum(dim=dims) + targets_f.sum(dim=dims)
                dice_score = (2.0 * inter + self.eps) / (denom + self.eps)
                dice_loss = 1.0 - dice_score.mean()

            total = self.bce_weight * bce + self.dice_weight * dice_loss
            return total, bce, dice_loss

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        total, _, _ = self.forward_with_components(logits, targets)
        return total

"""Định nghĩa kiến trúc mô hình Phân đoạn Khối u Não (Tác vụ B)."""
from __future__ import annotations

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn


class BinarySegmenter(nn.Module):
    """Wrapper chuẩn cho mô hình phân đoạn nhị phân xuất logits (B, 1, H, W)."""

    def __init__(
        self,
        model_name: str,
        encoder_name: str,
        decoder_name: str,
        net: nn.Module,
        norm_mode: str = "imagenet",
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.encoder_name = encoder_name
        self.decoder_name = decoder_name
        self.norm_mode = norm_mode
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


def build_segmenter(
    model_name: str = "resnet50_unet",
    cfg: dict | None = None,
    pretrained: bool = True,
) -> BinarySegmenter:
    """Khởi tạo mô hình phân đoạn nhị phân tương thích với RTX 3050 6GB."""
    mcfg = (cfg or {}).get("model", {})
    if model_name == "resnet50_unet":
        encoder_name = str(mcfg.get("encoder_name", "tu-resnet50"))
        raw_weights = mcfg.get("encoder_weights", True if encoder_name.startswith("tu-") else "imagenet")
        enc_weights = raw_weights if pretrained else None
        in_channels = int(mcfg.get("in_channels", 3))
        classes = int(mcfg.get("classes", 1))
        net = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=enc_weights,
            in_channels=in_channels,
            classes=classes,
            activation=None,
        )
        return BinarySegmenter(
            model_name="resnet50_unet",
            encoder_name=encoder_name,
            decoder_name="unet",
            net=net,
            norm_mode="imagenet",
        )
    raise ValueError(f"Kiến trúc phân đoạn chưa được hỗ trợ trong đêm nay: {model_name}")

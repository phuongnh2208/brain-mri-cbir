"""Factory khởi tạo các họ mô hình Phân lớp (Tác vụ A) & trích xuất đặc trưng CBIR (Tác vụ C)."""
from __future__ import annotations

import open_clip
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

MODERN_CONVNEXT_REGISTRY: dict[str, dict[str, object]] = {
    "convnextv2_tiny": {
        "timm_id": "convnextv2_tiny.fcmae_ft_in1k",
        "embed_dim": 768,
        "norm_mode": "imagenet",
        "license": "cc-by-nc-4.0",
    },
    "convnext_tiny_dinov3": {
        "timm_id": "convnext_tiny.dinov3_lvd1689m",
        "embed_dim": 768,
        "norm_mode": "imagenet",
        "license": "dinov3-license",
    },
}


DINOV3_ABLATIONS = {"convnext_tiny_dinov3_d1": 1e-5, "convnext_tiny_dinov3_d2": 3e-5}


def _create_timm_model(timm_id: str, pretrained: bool, **kwargs) -> nn.Module:
    """Khởi tạo mô hình timm; nếu pretrained=True mà tải thất bại phải báo lỗi rõ ràng, cấm fallback random."""
    try:
        return timm.create_model(timm_id, pretrained=pretrained, **kwargs)
    except Exception as exc:
        if pretrained:
            raise RuntimeError(
                f"Không thể tải trọng số pretrained cho '{timm_id}'. "
                "Tuyệt đối không âm thầm fallback sang random weights. "
                f"Lỗi gốc: {exc}"
            ) from exc
        raise


class BrainMRIClassifier(nn.Module):
    """Lớp bọc thống nhất cho cả 5 họ kiến trúc với giao diện forward() và extract_features()."""

    def __init__(self, model_name: str, backbone: nn.Module, head: nn.Module | None, embed_dim: int, norm_mode: str) -> None:
        super().__init__()
        self.model_name = model_name
        self.backbone = backbone
        self.head = head
        self.embed_dim = embed_dim
        self.norm_mode = norm_mode

    def extract_features(self, x: torch.Tensor, l2_normalize: bool = True) -> torch.Tensor:
        """Trích xuất vector đặc trưng trước lớp phân loại tuyến tính cuối cùng."""
        if self.head is None:
            # Nhóm timm có sẵn forward_features + forward_head(pre_logits=True)
            base = self.backbone.base_model.model if hasattr(self.backbone, "base_model") else self.backbone
            feats = base.forward_features(x)
            emb = base.forward_head(feats, pre_logits=True)
        else:
            emb = self.backbone(x)
        if l2_normalize:
            emb = F.normalize(emb.float(), p=2, dim=-1)
        return emb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.head is None:
            return self.backbone(x)
        emb = self.backbone(x)
        return self.head(emb)


def build_classifier(model_name: str, num_classes: int, cfg: dict, pretrained: bool = True) -> BrainMRIClassifier:
    """Khởi tạo 1 trong 5 họ mô hình chuẩn tại độ phân giải 224x224."""
    mcfg = cfg["models"].get(model_name, {})

    if model_name == "resnet50":
        m = timm.create_model("resnet50", pretrained=pretrained, num_classes=num_classes, drop_rate=0.2)
        return BrainMRIClassifier(model_name, m, None, embed_dim=2048, norm_mode="imagenet")

    if model_name == "convnext_tiny":
        m = _create_timm_model("convnext_tiny", pretrained=pretrained, num_classes=num_classes, drop_rate=0.2)
        return BrainMRIClassifier(model_name, m, None, embed_dim=768, norm_mode="imagenet")

    architecture = "convnext_tiny_dinov3" if model_name in DINOV3_ABLATIONS else model_name
    if architecture in MODERN_CONVNEXT_REGISTRY:
        spec = MODERN_CONVNEXT_REGISTRY[architecture]
        drop_rate = float(mcfg.get("cls", {}).get("drop_rate", 0.2)) if num_classes > 0 else 0.0
        m = _create_timm_model(
            str(spec["timm_id"]),
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
        )
        if mcfg.get("cls", {}).get("grad_checkpointing", False):
            m.set_grad_checkpointing(True)
        embed_dim = int(spec["embed_dim"])
        if int(m.num_features) != embed_dim:
            raise ValueError(
                f"Kích thước embedding thực tế của '{model_name}' ({m.num_features}) "
                f"khác giá trị kỳ vọng ({embed_dim})."
            )
        return BrainMRIClassifier(model_name, m, None, embed_dim=embed_dim, norm_mode=str(spec["norm_mode"]))

    if model_name == "swin_tiny":
        m = timm.create_model(
            "swin_tiny_patch4_window7_224", pretrained=pretrained, num_classes=num_classes, drop_rate=0.2
        )
        return BrainMRIClassifier(model_name, m, None, embed_dim=768, norm_mode="imagenet")

    if model_name == "dinov2_vits14":
        m = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m", pretrained=pretrained, img_size=224, num_classes=num_classes
        )
        if mcfg.get("cls", {}).get("grad_checkpointing", True):
            m.set_grad_checkpointing(True)
        ft_mode = mcfg.get("finetune", "lora")
        if ft_mode == "lora":
            m.patch_embed.register_forward_hook(lambda mod, inp, out: out.requires_grad_(True))
            lcfg = mcfg.get("lora", {})
            peft_cfg = LoraConfig(
                r=int(lcfg.get("r", 8)),
                lora_alpha=int(lcfg.get("alpha", 16)),
                lora_dropout=float(lcfg.get("dropout", 0.1)),
                target_modules=list(lcfg.get("target_modules", ["qkv", "proj"])),
                modules_to_save=["head"],
            )
            m = get_peft_model(m, peft_cfg)
        elif ft_mode == "partial":
            for p in m.parameters():
                p.requires_grad = False
            for blk in m.blocks[-3:]:
                for p in blk.parameters():
                    p.requires_grad = True
            for p in m.norm.parameters():
                p.requires_grad = True
            for p in m.head.parameters():
                p.requires_grad = True
        elif ft_mode == "linear_probe":
            for p in m.parameters():
                p.requires_grad = False
            for p in m.head.parameters():
                p.requires_grad = True
        return BrainMRIClassifier(model_name, m, None, embed_dim=384, norm_mode="imagenet")

    if model_name == "biomedclip_vitb16":
        clip_model, _ = open_clip.create_model_from_pretrained(
            "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        )
        visual = clip_model.visual
        del clip_model
        if mcfg.get("cls", {}).get("grad_checkpointing", True):
            visual.set_grad_checkpointing(True)
        ft_mode = mcfg.get("finetune", "lora")
        if ft_mode == "lora":
            visual.trunk.patch_embed.register_forward_hook(lambda mod, inp, out: out.requires_grad_(True))
            lcfg = mcfg.get("lora", {})
            peft_cfg = LoraConfig(
                r=int(lcfg.get("r", 8)),
                lora_alpha=int(lcfg.get("alpha", 16)),
                lora_dropout=float(lcfg.get("dropout", 0.1)),
                target_modules=list(lcfg.get("target_modules", ["qkv", "proj"])),
            )
            visual = get_peft_model(visual, peft_cfg)
        elif ft_mode == "linear_probe":
            for p in visual.parameters():
                p.requires_grad = False
        head = nn.Linear(512, num_classes)
        return BrainMRIClassifier(model_name, visual, head, embed_dim=512, norm_mode="openclip")

    raise ValueError(f"Chưa hỗ trợ model_name='{model_name}'")

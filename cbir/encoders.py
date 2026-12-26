"""Load one frozen FP32 encoder and its deterministic evaluation transform."""
import hashlib
from importlib.metadata import version
from pathlib import Path

import numpy as np
import open_clip
import timm
import torch
import yaml
from torchvision import transforms as T

from data.dataset import get_transforms
from models.classifiers import DINOV3_ABLATIONS, MODERN_CONVNEXT_REGISTRY, build_classifier
from train.eval_stage2_classification import OFFICIAL_RUNS

MODERN_FROZEN_MAP: dict[str, str] = {
    "convnext_tiny_frozen": "convnext_tiny",
    "convnextv2_tiny_frozen": "convnextv2_tiny",
    "convnext_tiny_dinov3_frozen": "convnext_tiny_dinov3",
}

MODERN_FINETUNED_MAP: dict[str, str] = {
    **{name: name for name in DINOV3_ABLATIONS},
    "convnextv2_tiny_ft": "convnextv2_tiny",
    "convnext_tiny_dinov3_ft": "convnext_tiny_dinov3",
    "convnext_tiny_dinov3_hpo": "convnext_tiny_dinov3",
    "convnext_tiny_dinov3_trial3": "convnext_tiny_dinov3",
}


def load(name, device, cfg, checkpoint_path=None):
    if name in OFFICIAL_RUNS:
        run = OFFICIAL_RUNS[name]
        path = run / "best_model.pt"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["model_name"] != name:
            raise ValueError(path)
        run_cfg = yaml.safe_load((run / "config_snapshot.yaml").read_text(encoding="utf8"))
        model = build_classifier(name, ck["num_classes"], run_cfg, pretrained=False)
        model.load_state_dict(ck["state_dict"], strict=True)
        transform = get_transforms(run_cfg, is_train=False, norm_mode=model.norm_mode)
        preprocess = lambda im: transform(image=np.array(im))["image"]
        source = str(path)
        forward = lambda x: model.extract_features(x, l2_normalize=False)
    elif name in MODERN_FROZEN_MAP:
        base_name = MODERN_FROZEN_MAP[name]
        timm_id = str(MODERN_CONVNEXT_REGISTRY[base_name]["timm_id"]) if base_name in MODERN_CONVNEXT_REGISTRY else base_name
        frozen_cfg = {**cfg, "models": {**cfg.get("models", {}), base_name: {"cls": {"grad_checkpointing": False}}}}
        model = build_classifier(base_name, 0, frozen_cfg, pretrained=True)
        data_cfg = timm.data.resolve_model_data_config(model.backbone)
        transform = timm.data.create_transform(**data_cfg, is_training=False)
        preprocess = transform
        source = f"timm/{timm_id}"
        forward = lambda x: model.extract_features(x, l2_normalize=False)
    elif name in MODERN_FINETUNED_MAP:
        base_name = MODERN_FINETUNED_MAP[name]
        ckpt_str = checkpoint_path or cfg.get("cbir_checkpoints", {}).get(name, "")
        if not ckpt_str:
            raise FileNotFoundError(
                f"Chưa khai báo đường dẫn checkpoint fine-tune cho encoder '{name}'. "
                "Vui lòng huấn luyện Tác vụ A trước và điền đường dẫn best_model.pt vào cấu hình."
            )
        path = Path(ckpt_str)
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy checkpoint fine-tune cho '{name}': {path}")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck.get("model_name") != base_name:
            raise ValueError(
                f"Checkpoint {path} có model_name='{ck.get('model_name')}', không khớp '{base_name}'."
            )
        snap = path.parent / "config_snapshot.yaml"
        run_cfg = yaml.safe_load(snap.read_text(encoding="utf8")) if snap.is_file() else cfg
        model = build_classifier(base_name, int(ck["num_classes"]), run_cfg, pretrained=False)
        model.load_state_dict(ck["state_dict"], strict=True)
        transform = get_transforms(run_cfg, is_train=False, norm_mode=model.norm_mode)
        preprocess = lambda im: transform(image=np.array(im))["image"]
        source = str(path)
        forward = lambda x: model.extract_features(x, l2_normalize=False)
    elif name == "dinov2_vits14":
        cfg = {**cfg, "models": {name: {"finetune": "linear_probe", "cls": {"grad_checkpointing": False}}}}
        model = build_classifier(name, 0, cfg)
        source = "timm/vit_small_patch14_dinov2.lvd142m"
        transform = T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224),
                               T.ToTensor(), T.Normalize((.485,.456,.406), (.229,.224,.225))])
        preprocess = transform
        forward = lambda x: model.extract_features(x, l2_normalize=False)
    elif name == "biomedclip_vitb16":
        source = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
        clip, transform = open_clip.create_model_from_pretrained(source)
        model = clip.visual
        preprocess = transform
        forward = model
    else:
        raise ValueError(name)
    digest = hashlib.sha256()
    for key, tensor in model.state_dict().items():
        digest.update(key.encode())
        digest.update(tensor.contiguous().numpy().tobytes())
    model.requires_grad_(False).eval().to(device)
    info = dict(name=name, source=source, weights=digest.hexdigest(), preprocessing=str(transform),
                precision="fp32", versions={p:version(p) for p in
                ["torch","torchvision","timm","open_clip_torch","Pillow","albumentations","numpy"]})
    return forward, preprocess, info

"""Load one frozen FP32 encoder and its deterministic evaluation transform."""
import hashlib
from importlib.metadata import version

import numpy as np
import open_clip
import torch
import yaml
from torchvision import transforms as T

from data.dataset import get_transforms
from models.classifiers import build_classifier
from train.eval_stage2_classification import OFFICIAL_RUNS


def load(name, device, cfg):
    if name in OFFICIAL_RUNS:
        run = OFFICIAL_RUNS[name]
        path = run / "best_model.pt"
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["model_name"] != name:
            raise ValueError(path)
        cfg = yaml.safe_load((run / "config_snapshot.yaml").read_text(encoding="utf8"))
        model = build_classifier(name, ck["num_classes"], cfg, pretrained=False)
        model.load_state_dict(ck["state_dict"], strict=True)
        transform = get_transforms(cfg, is_train=False)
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

"""Smoke/unit test Grad-CAM++ (Giai đoạn 3.1). Chạy: python tests/test_xai_gradcampp.py (hoặc pytest).
Chỉ dùng ảnh VALIDATION (1 ảnh/lớp). Kiểm tra: gradient tồn tại, hữu hạn, shape, khớp công thức float64,
bảo toàn sum g*A = logit - hằng số, forward không đổi khi gắn hook LN, tái lập, CAM không rỗng trên tập con val,
tách bạch legacy vs corrected và gỡ sạch hook khi thoát context manager."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train.xai as X  # noqa: E402
from train.xai_diagnose import RUNS, assert_clean_hooks, maps  # noqa: E402


def _val_images(cfg):
    man = pd.read_csv(ROOT / cfg["paths"]["manifest"], keep_default_na=False)
    v = man[(man.source_dataset == "figshare") & (man.split == "val")].sort_values("image_id")
    return [g.iloc[len(g) // 2] for _, g in v.groupby("label_id")]


def check_model(name: str):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, _ = X.load_run(ROOT / RUNS[name], dev)
    assert next(model.parameters()).dtype == torch.float32 and not model.training
    bias = model.backbone.get_classifier().bias.detach()

    # 1) Kiểm tra tách bạch legacy (không có sigma-detach hook trên ConvNeXt) và gỡ sạch hook
    assert_clean_hooks(model)
    with X.GradCAMPlusPlus(model, legacy_targets=True) as cf_leg:
        assert len(cf_leg.layer._forward_hooks) == 1
        if name == "convnext_tiny":
            assert len(model.backbone.head.norm._forward_hooks) == 0
    assert_clean_hooks(model)

    # 2) Kiểm tra cấu hình corrected trên 1 ảnh val / lớp
    for r in _val_images(cfg):
        x, _ = X.prep(cfg, model.norm_mode, str(ROOT / r.image_path), dev)
        with torch.no_grad():
            ref_logits = model(x)
        with X.GradCAMPlusPlus(model, legacy_targets=False) as cf:
            assert len(cf.layer._forward_hooks) == 1
            if name == "convnext_tiny":
                assert len(model.backbone.head.norm._forward_hooks) == 1
            cam1, c, probs = cf(x, None)
            assert cf.grad is not None and cf.grad.abs().sum() > 0, "không có gradient"
            A, g = cf.act.detach().float(), cf.grad.detach().float()
            assert torch.isfinite(A).all() and torch.isfinite(g).all()
            assert cam1.shape == tuple(x.shape[-2:]) and np.isfinite(cam1).all() and cam1.min() >= 0 and cam1.max() <= 1
            assert np.allclose(probs, torch.softmax(ref_logits, -1)[0].cpu().numpy(), atol=1e-5), "hook làm đổi forward"
            if cf.nhwc:
                A, g = A.permute(0, 3, 1, 2), g.permute(0, 3, 1, 2)
            m = F.relu(maps(A, g)["gradcampp"])[None, None].float()
            m = F.interpolate(m, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            m = ((m - m.min()) / (m.max() - m.min() + 1e-8)).cpu().numpy()
            assert np.abs(m - cam1).max() < 1e-4, "lệch công thức Grad-CAM++ float64"
            cons = float((g.double() * A.double()).sum())
            target = float(ref_logits[0, c] - bias[c])
            if name == "convnext_tiny":
                hd = model.backbone.head
                target -= float(hd.fc.weight[c] @ hd.norm.bias)
            assert abs(cons - target) <= 0.02 * abs(target) + 1e-3, f"{name}: bảo toàn sai {cons} vs {target}"
            cam2, _, _ = cf(x, None)
            assert np.array_equal(cam1, cam2), "không tái lập"
            assert cam1.any(), f"{name}: CAM rỗng trên ảnh val {r.image_id}"
        assert_clean_hooks(model)
    print(f"[PASS] {name}")


def test_resnet50():
    check_model("resnet50")


def test_convnext_tiny():
    check_model("convnext_tiny")


def test_swin_tiny():
    check_model("swin_tiny")


if __name__ == "__main__":
    for n in RUNS:
        check_model(n)

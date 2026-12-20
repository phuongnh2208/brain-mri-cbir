"""Chẩn đoán Grad-CAM++ (Giai đoạn 3.1). Chỉ dùng tập VALIDATION (18 ảnh, 6 PID/lớp).

Thiết kế explicit, tách bạch hoàn toàn `legacy` và `corrected`:
- Không phụ thuộc chuỗi nhãn để chọn implementation.
- Không để hook sigma-detach xuất hiện trong `legacy` (có assert kiểm chứng).
- Không đăng ký trùng forward hook (có assert kiểm chứng `len(_forward_hooks) == 1`).
- Luôn gỡ hook trong `try ... finally` / context manager kể cả khi có exception.
- So sánh công thức float64 trên ĐÚNG activation, gradient và target layer của cấu hình tương ứng.
- Đo Forward Error so với forward sạch không hook (`torch.no_grad()`).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train.xai import GradCAMPlusPlus, load_run, prep, read_mask  # noqa: E402

RUNS = {
    "resnet50": "outputs/cls/resnet50_figshare_split_s42_main_20261206_161346",
    "convnext_tiny": "outputs/cls/convnext_tiny_figshare_split_s42_20261212_204319",
    "swin_tiny": "outputs/cls/swin_tiny_figshare_split_s42_20261212_210040",
}
OUT = ROOT / "outputs/thesis_experiments/03_scientific_review/gradcam_debug"


def maps(A: torch.Tensor, g: torch.Tensor) -> dict[str, torch.Tensor]:
    """Trả dict bản đồ TRƯỚC ReLU cuối (float64) theo đúng định nghĩa từng phương pháp."""
    A, g = A.double(), g.double()
    S = A.sum((2, 3), keepdim=True)
    num, den = g ** 2, 2 * g ** 2 + S * g ** 3
    alpha = torch.where(den != 0, num / torch.where(den != 0, den, torch.ones_like(den)), torch.zeros_like(den))
    w_pp = (alpha * F.relu(g)).sum((2, 3), keepdim=True)
    w_gc = g.mean((2, 3), keepdim=True)
    return {
        "gradcampp": (w_pp * A).sum(1)[0],
        "gradcam": (w_gc * A).sum(1)[0],
        "layercam": (F.relu(g) * A).sum(1)[0],
    }


def finalize(m: torch.Tensor, size: tuple[int, int], mask: np.ndarray):
    cam = F.relu(m)[None, None].float()
    cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = (cam / (cam.max() + 1e-8)).cpu().numpy()
    empty = not cam.any()
    e = float(cam[mask].sum() / (cam.sum() + 1e-8))
    hit = bool((not empty) and mask[np.unravel_index(cam.argmax(), cam.shape)])
    return cam, empty, e, hit


def val_subset(cfg: dict, n_per_class: int = 6) -> pd.DataFrame:
    man = pd.read_csv(ROOT / cfg["paths"]["manifest"], keep_default_na=False)
    v = man[(man.source_dataset == "figshare") & (man.split == "val")].sort_values("image_id")
    rows = []
    for _, sub in v.groupby("label_id"):
        for _, grp in list(sub.groupby("patient_or_cluster_id"))[:n_per_class]:
            rows.append(grp.iloc[len(grp) // 2])
    return pd.DataFrame(rows).reset_index(drop=True)


def assert_clean_hooks(model) -> None:
    """Đảm bảo không còn forward hook nào sót lại trên bất kỳ submodule nào của model."""
    for mod_name, mod in model.named_modules():
        assert len(mod._forward_hooks) == 0, f"Hook sót lại trên {mod_name}: {mod._forward_hooks}"


def main() -> None:
    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    configs = [
        ("legacy", True),
        ("corrected", False),
    ]
    recs = []
    sub = None

    for name, rd in RUNS.items():
        model, cfg, _ = load_run(ROOT / rd, dev)
        if sub is None:
            sub = val_subset(cfg, n_per_class=6)
        dtype = str(next(model.parameters()).dtype)

        # Forward sạch (không có hook nào) để làm mốc đo Forward Error & class dự đoán
        assert_clean_hooks(model)
        clean_cache = {}
        with torch.no_grad():
            for _, r in sub.iterrows():
                x, _ = prep(cfg, model.norm_mode, str(ROOT / r.image_path), dev)
                logits_clean = model(x).detach()
                probs_clean = torch.softmax(logits_clean.float(), -1)[0].cpu().numpy()
                c_clean = int(logits_clean.argmax(1).item())
                mask = read_mask(str(ROOT / r.mask_path), x.shape[-2:])
                clean_cache[r.image_id] = (x, logits_clean, probs_clean, c_clean, mask)

        for cfg_name, is_legacy in configs:
            assert_clean_hooks(model)
            with GradCAMPlusPlus(model, legacy_targets=is_legacy) as cam_fn:
                # Kiểm tra hook hợp lệ và không trùng lặp
                assert len(cam_fn.layer._forward_hooks) == 1, f"Trùng forward hook trên {cam_fn.target_layer_name}"
                if name == "convnext_tiny":
                    ln_hooks = len(model.backbone.head.norm._forward_hooks)
                    if is_legacy:
                        assert ln_hooks == 0, "Legacy ConvNeXt không được có sigma-detach hook!"
                    else:
                        assert ln_hooks == 1, "Corrected ConvNeXt phải có đúng 1 sigma-detach hook!"

                for _, r in sub.iterrows():
                    x, logits_clean, probs_clean, c_clean, mask = clean_cache[r.image_id]
                    cam1, c_out, probs_out = cam_fn(x, c_clean)
                    assert c_out == c_clean
                    fwd_err_prob = float(np.abs(probs_out - probs_clean).max())

                    A = cam_fn.act.detach().float()
                    g = cam_fn.grad.detach().float()
                    if cam_fn.nhwc:
                        A, g = A.permute(0, 3, 1, 2), g.permute(0, 3, 1, 2)

                    # So khớp công thức float64 trên ĐÚNG A, g vừa thu được
                    m_dict = maps(A, g)
                    cam_ref, empty_ref, _, _ = finalize(m_dict["gradcampp"], x.shape[-2:], mask)
                    formula_err = float(np.abs(cam1 - cam_ref).max())

                    # Kiểm tra tái lập
                    cam2, _, _ = cam_fn(x, c_clean)
                    repeat_diff = float(np.abs(cam1 - cam2).max())

                    empty = not cam1.any()
                    energy = float(cam1[mask].sum() / (cam1.sum() + 1e-8))
                    hit = bool((not empty) and mask[np.unravel_index(cam1.argmax(), cam1.shape)])

                    _, gc_empty, gc_e, gc_hit = finalize(m_dict["gradcam"], x.shape[-2:], mask)
                    _, lc_empty, lc_e, lc_hit = finalize(m_dict["layercam"], x.shape[-2:], mask)

                    recs.append(dict(
                        model=name,
                        configuration=cfg_name,
                        target_layer=cam_fn.target_layer_name,
                        gradient_rule=cam_fn.gradient_rule,
                        image_id=r.image_id,
                        pid=r.patient_or_cluster_id,
                        label=int(r.label_id),
                        pred=c_clean,
                        dtype=dtype,
                        act_shape="x".join(map(str, A.shape)),
                        act_frac_neg=float((A < 0).float().mean()),
                        grad_frac_zero=float((g == 0).float().mean()),
                        finite=bool(torch.isfinite(A).all() and torch.isfinite(g).all() and np.isfinite(cam1).all()),
                        euler_sum_gA=float((g.double() * A.double()).sum()),
                        gradcampp_empty=bool(empty),
                        gradcampp_energy=energy,
                        gradcampp_hit=bool(hit),
                        gradcam_empty=bool(gc_empty),
                        gradcam_energy=gc_e,
                        gradcam_hit=bool(gc_hit),
                        layercam_empty=bool(lc_empty),
                        layercam_energy=lc_e,
                        layercam_hit=bool(lc_hit),
                        formula_error=formula_err,
                        forward_error=fwd_err_prob,
                        repeat_maxdiff=repeat_diff,
                    ))
            assert_clean_hooks(model)

        del model
        torch.cuda.empty_cache()

    df = pd.DataFrame(recs)
    df.to_csv(OUT / "val_diagnostics_per_image.csv", index=False)

    agg = (
        df.groupby(["model", "configuration", "target_layer", "gradient_rule"], sort=False)
        .agg(
            n=("image_id", "size"),
            finite_all=("finite", "all"),
            empty_cam=("gradcampp_empty", "sum"),
            pointing_game=("gradcampp_hit", "mean"),
            energy_inside_mask=("gradcampp_energy", "mean"),
            formula_error_max=("formula_error", "max"),
            forward_error_max=("forward_error", "max"),
            repeat_maxdiff=("repeat_maxdiff", "max"),
            euler_abs_mean=("euler_sum_gA", lambda s: float(np.abs(s).mean())),
            gradcam_empty=("gradcam_empty", "sum"),
            gradcam_energy=("gradcam_energy", "mean"),
            layercam_empty=("layercam_empty", "sum"),
            layercam_energy=("layercam_energy", "mean"),
        )
        .reset_index()
    )
    agg.to_csv(OUT / "val_diagnostics_summary.csv", index=False)
    print(agg[["model", "configuration", "target_layer", "gradient_rule", "empty_cam", "pointing_game", "energy_inside_mask", "formula_error_max", "forward_error_max"]].to_string(index=False))


if __name__ == "__main__":
    main()

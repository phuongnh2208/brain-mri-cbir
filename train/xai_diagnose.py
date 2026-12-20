"""Chẩn đoán Grad-CAM++ (Giai đoạn 3). Chỉ dùng tập VALIDATION để chọn/kiểm tra lớp mục tiêu.

Kiểm tra: hook vs autograd.grad, thống kê activation/gradient, NaN/Inf, dtype, tái lập,
so khớp công thức gốc (float64, alpha = g^2 / (2 g^2 + sum(A) g^3)), đồng nhất thức Euler
cho đầu LayerNorm (sum_k g_k * sum_ij A_k = 0), và so sánh Grad-CAM / Grad-CAM++ / LayerCAM
trên nhiều lớp mục tiêu ứng viên. Không sửa checkpoint / manifest.
"""
from __future__ import annotations

import json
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


def candidates(model):
    b = model.backbone
    n = model.model_name
    if n == "resnet50":
        return {"layer4[-1] (hiện tại)": (b.layer4[-1], False)}
    if n == "convnext_tiny":
        return {"stages[-1] (hiện tại)": (b.stages[-1], False),
                "stages[-1] + head.norm sigma-detached": (b.stages[-1], False),
                "stages[-1].blocks[-1].mlp.act (GELU, NHWC)": (b.stages[-1].blocks[-1].mlp.act, True)}
    return {"layers[-1].blocks[-1].norm1 (hiện tại)": (b.layers[-1].blocks[-1].norm1, True),
            "layers[-1] (đầu ra khối cuối, NHWC)": (b.layers[-1], True),
            "norm (LayerNorm cuối, NHWC)": (b.norm, True)}


class Probe:
    def __init__(self, layer, nhwc):
        self.nhwc, self.act, self.grad = nhwc, None, None
        self.h = layer.register_forward_hook(self._f)

    def _f(self, m, i, o):
        self.act = o
        o.register_hook(lambda g: setattr(self, "grad", g))

    def run(self, model, x, c):
        model.zero_grad(set_to_none=True)
        logits = model(x)
        act = self.act
        g_ag = torch.autograd.grad(logits[0, c], act, retain_graph=True)[0]
        logits[0, c].backward()
        A, g = act.detach(), self.grad.detach()
        if self.nhwc:
            A, g, g_ag = A.permute(0, 3, 1, 2), g.permute(0, 3, 1, 2), g_ag.permute(0, 3, 1, 2)
        return logits.detach(), A, g, g_ag


def maps(A, g):
    """Trả dict bản đồ TRƯỚC ReLU cuối (float64) theo đúng định nghĩa từng phương pháp."""
    A, g = A.double(), g.double()
    S = A.sum((2, 3), keepdim=True)
    num, den = g ** 2, 2 * g ** 2 + S * g ** 3
    alpha = torch.where(den != 0, num / torch.where(den != 0, den, torch.ones_like(den)), torch.zeros_like(den))
    w_pp = (alpha * F.relu(g)).sum((2, 3), keepdim=True)
    w_gc = g.mean((2, 3), keepdim=True)
    return {"gradcampp": (w_pp * A).sum(1)[0], "gradcam": (w_gc * A).sum(1)[0], "layercam": (F.relu(g) * A).sum(1)[0]}


def finalize(m, size, mask):
    cam = F.relu(m)[None, None].float()
    cam = F.interpolate(cam, size=size, mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = (cam / (cam.max() + 1e-8)).cpu().numpy()
    empty = not cam.any()
    e = float(cam[mask].sum() / (cam.sum() + 1e-8))
    hit = bool((not empty) and mask[np.unravel_index(cam.argmax(), cam.shape)])
    return cam, empty, e, hit


def val_subset(cfg, n_per_class=6):
    man = pd.read_csv(ROOT / cfg["paths"]["manifest"], keep_default_na=False)
    v = man[(man.source_dataset == "figshare") & (man.split == "val")].sort_values("image_id")
    # 1 lát giữa / PID, tối đa n_per_class PID / lớp (đại diện, tất định)
    rows = []
    for c, sub in v.groupby("label_id"):
        for _, grp in list(sub.groupby("patient_or_cluster_id"))[:n_per_class]:
            rows.append(grp.iloc[len(grp) // 2])
    return pd.DataFrame(rows)


def main():
    torch.manual_seed(0)
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    recs, summ = [], {}
    sub = None
    for name, rd in RUNS.items():
        model, cfg, cn = load_run(ROOT / rd, dev)
        if sub is None:
            sub = val_subset(cfg)
        dtype = str(next(model.parameters()).dtype)
        for lname, (layer, nhwc) in candidates(model).items():
            pr = Probe(layer, nhwc)
            hk = None
            if "sigma-detached" in lname:
                from train.xai import ln_sigma_detach_hook
                hk = model.backbone.head.norm.register_forward_hook(ln_sigma_detach_hook)
            ref = GradCAMPlusPlus(model) if "hiện tại" in lname else None
            for _, r in sub.iterrows():
                x, _ = prep(cfg, model.norm_mode, str(r.image_path), dev)
                c = int(model(x).argmax(1)) if True else None
                logits, A, g, g_ag = pr.run(model, x, c)
                mask = read_mask(str(r.mask_path), x.shape[-2:])
                S = A.double().sum((2, 3))
                G = g.double().sum((2, 3))
                bias = 0.0
                rec = dict(model=name, layer=lname, image_id=r.image_id, pid=r.patient_or_cluster_id, label=int(r.label_id), pred=c,
                           logit=float(logits[0, c]), dtype=dtype, act_shape="x".join(map(str, A.shape)),
                           act_min=float(A.min()), act_max=float(A.max()), act_frac_neg=float((A < 0).float().mean()),
                           grad_absmax=float(g.abs().max()), grad_frac_zero=float((g == 0).float().mean()),
                           finite=bool(torch.isfinite(A).all() and torch.isfinite(g).all()),
                           hook_vs_autograd_maxdiff=float((g - g_ag).abs().max()),
                           euler_sum_gA=float((g.double() * A.double()).sum()),
                           grad_spatial_std=float(g.double().std((2, 3)).max()))
                for k, m in maps(A, g).items():
                    _, empty, e, hit = finalize(m, x.shape[-2:], mask)
                    rec[f"{k}_frac_pos"] = float((m > 0).double().mean())
                    rec[f"{k}_empty"], rec[f"{k}_energy"], rec[f"{k}_hit"] = empty, e, hit
                if ref is not None:  # so khớp implementation hiện tại với công thức gốc float64 + tái lập
                    cam1, _, _ = ref(x, c)
                    cam2, _, _ = ref(x, c)
                    camr, *_ = finalize(maps(A, g)["gradcampp"], x.shape[-2:], mask)
                    rec["impl_vs_formula_maxdiff"] = float(np.abs(cam1 - camr).max())
                    rec["repeat_maxdiff"] = float(np.abs(cam1 - cam2).max())
                recs.append(rec)
            pr.h.remove()
            if hk is not None:
                hk.remove()
            if ref is not None:
                ref.close()
        del model
        torch.cuda.empty_cache()
    df = pd.DataFrame(recs)
    df.to_csv(OUT / "val_diagnostics_per_image.csv", index=False)
    agg = df.groupby(["model", "layer"]).agg(
        n=("image_id", "size"), act_frac_neg=("act_frac_neg", "mean"), finite_all=("finite", "all"),
        hook_vs_autograd_max=("hook_vs_autograd_maxdiff", "max"), grad_frac_zero=("grad_frac_zero", "mean"),
        euler_abs_mean=("euler_sum_gA", lambda s: float(np.abs(s).mean())), logit_mean=("logit", "mean"),
        grad_spatial_std_max=("grad_spatial_std", "max"),
        gradcampp_empty=("gradcampp_empty", "sum"), gradcam_empty=("gradcam_empty", "sum"), layercam_empty=("layercam_empty", "sum"),
        gradcampp_frac_pos=("gradcampp_frac_pos", "mean"), gradcam_frac_pos=("gradcam_frac_pos", "mean"),
        gradcampp_energy=("gradcampp_energy", "mean"), gradcam_energy=("gradcam_energy", "mean"), layercam_energy=("layercam_energy", "mean"),
        gradcampp_hit=("gradcampp_hit", "mean"), gradcam_hit=("gradcam_hit", "mean"), layercam_hit=("layercam_hit", "mean"),
    ).reset_index()
    if "impl_vs_formula_maxdiff" in df:
        agg = agg.merge(df.groupby(["model", "layer"])[["impl_vs_formula_maxdiff", "repeat_maxdiff"]].max().reset_index(), how="left")
    agg.to_csv(OUT / "val_diagnostics_summary.csv", index=False)
    print(agg.to_string())


if __name__ == "__main__":
    main()

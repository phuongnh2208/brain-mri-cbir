"""Grad-CAM++ cho Tác vụ A (ResNet-50, ConvNeXt-Tiny, Swin-Tiny) + lưới ca đúng/sai + đánh giá định lượng với mask GT.

Cài đặt thủ công (không phụ thuộc thư viện ngoài). Lớp mục tiêu:
  resnet50      -> backbone.layer4[-1]            (NCHW 7x7)
  convnext_tiny -> backbone.stages[-1]            (NCHW 7x7) + sigma của head.norm coi là hằng (ln_sigma_detach_hook)
  swin_tiny     -> backbone.norm                  (NHWC 7x7, LayerNorm cuối trước avgpool+fc)
  (--legacy-targets: cấu hình cũ GĐ2 — ConvNeXt không hook, Swin layers[-1].blocks[-1].norm1)
  Lý do: xem outputs/thesis_experiments/03_scientific_review/gradcam_debug_report.md
Lớp được giải thích mặc định = lớp DỰ ĐOÁN (logit của lớp đó). Chạy FP32, model.eval().
Mask GT chỉ dùng để ĐO chất lượng bản đồ (không dùng cho CBIR / chọn model).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.dataset import get_transforms  # noqa: E402
from models.classifiers import build_classifier  # noqa: E402


LEGACY_TARGETS = False  # True = tái lập cấu hình cũ (Giai đoạn 2) để đối chiếu


def target_layer(model, legacy_targets: bool = False) -> tuple[torch.nn.Module, bool, str]:
    """Trả (module, is_nhwc, layer_name). Quy tắc (Giai đoạn 3, chọn trên VALIDATION theo nguyên lý bảo toàn):
    lớp không gian cuối cùng mà từ đó tới logit là (xấp xỉ) tuyến tính, sao cho sum g*A = logit - bias.
    """
    b = model.backbone
    if model.model_name == "resnet50":
        return b.layer4[-1], False, "backbone.layer4[-1]"
    if model.model_name == "convnext_tiny":
        return b.stages[-1], False, "backbone.stages[-1]"
    if model.model_name == "swin_tiny":
        if legacy_targets:
            return b.layers[-1].blocks[-1].norm1, True, "backbone.layers[-1].blocks[-1].norm1"
        return b.norm, True, "backbone.norm"
    raise ValueError(f"Grad-CAM++ chưa hỗ trợ {model.model_name} (ViT DINOv2/BiomedCLIP dùng Attention Rollout, ngoài phạm vi Tuần 4)")


def ln_sigma_detach_hook(mod, inp, out):
    """Forward hook cho LayerNorm SAU global-pool (ConvNeXt head.norm).

    Giá trị forward giữ nguyên tuyệt đối; chỉ coi sigma (độ lệch chuẩn theo kênh) là hằng số khi lấy đạo hàm
    (quy tắc LN của Ali et al., ICML 2022). Lý do: LN(lambda*p + mu*1) = LN(p) => theo định lý Euler,
    sum_k g_k * sum_ij A_k(ij) = 0 với mọi ảnh, nên mọi bản đồ dạng gradient x activation tại stages[-1]
    có tổng không gian triệt tiêu (đã đo: |sum g*A| ~ 5e-7 so với logit ~ 2.2). Với sigma cố định, đầu
    pool -> (p - mean)/sigma -> fc là tuyến tính theo A, nên sum g*A = logit - bias (bảo toàn).
    """
    x = inp[0]
    mu = x.mean(1, keepdim=True)
    var = (x - mu).pow(2).mean(1, keepdim=True).detach()
    y = (x - mu) / torch.sqrt(var + mod.eps)
    y = y * mod.weight.view(1, -1, 1, 1) + mod.bias.view(1, -1, 1, 1)
    if not torch.allclose(y, out, atol=1e-4, rtol=1e-4):
        raise RuntimeError("ln_sigma_detach_hook làm thay đổi forward")
    return y


class GradCAMPlusPlus:
    def __init__(self, model, legacy_targets: bool | None = None) -> None:
        self.model = model.eval()
        self.legacy_targets = LEGACY_TARGETS if legacy_targets is None else bool(legacy_targets)
        self.layer, self.nhwc, self.target_layer_name = target_layer(model, legacy_targets=self.legacy_targets)
        self.gradient_rule = "standard_autograd"
        self.act = None
        self.grad = None
        self.h = self.layer.register_forward_hook(self._fwd)
        self.h_ln = None
        if model.model_name == "convnext_tiny" and not self.legacy_targets:
            self.h_ln = model.backbone.head.norm.register_forward_hook(ln_sigma_detach_hook)
            self.gradient_rule = "modified_gradient_ln_sigma_detach"

    def _fwd(self, m, i, out) -> None:
        self.act = out
        out.register_hook(lambda g: setattr(self, "grad", g))

    def close(self) -> None:
        if self.h is not None:
            self.h.remove()
            self.h = None
        if self.h_ln is not None:
            self.h_ln.remove()
            self.h_ln = None

    def __enter__(self) -> "GradCAMPlusPlus":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __call__(self, x: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int, np.ndarray]:
        """x: (1,3,H,W). Trả (cam[H,W] ∈ [0,1], class_explained, probs)."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        self.last_logits = logits.detach()
        probs = torch.softmax(logits.float(), -1)[0].detach().cpu().numpy()
        c = int(logits.argmax(1).item()) if class_idx is None else int(class_idx)
        logits[0, c].backward()
        if self.grad is None:
            raise RuntimeError("Không có gradient tại lớp mục tiêu (kiểm tra torch.no_grad / requires_grad)")
        A, g = self.act.detach().float(), self.grad.detach().float()
        if not (torch.isfinite(A).all() and torch.isfinite(g).all()):
            raise ValueError("Activation/gradient không hữu hạn")
        if self.nhwc:
            A, g = A.permute(0, 3, 1, 2), g.permute(0, 3, 1, 2)
        sumA = A.sum(dim=(2, 3), keepdim=True)
        # Rút g² ở tử và mẫu để tránh mất độ chính xác khi gradient rất nhỏ.
        denom = 2 + sumA * g
        valid = (g != 0) & (denom.abs() > 1e-7)
        alpha = torch.where(valid, torch.reciprocal(denom), 0.0)
        w = (alpha * F.relu(g)).sum(dim=(2, 3), keepdim=True)
        cam = F.relu((w * A).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        if not torch.isfinite(cam).all().item():
            raise ValueError(f"Grad-CAM++ không hữu hạn cho {self.model.model_name}")
        return cam.cpu().numpy(), c, probs


def load_run(run_dir: Path, device):
    cfg = yaml.safe_load((run_dir / "config_snapshot.yaml").read_text(encoding="utf-8"))
    ck = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=False)
    m = build_classifier(ck["model_name"], ck["num_classes"], cfg, pretrained=False).to(device)
    m.load_state_dict(ck["state_dict"])
    for p in m.parameters():
        p.requires_grad_(True)
    return m.eval(), cfg, ck["class_names"]


def _imread_gray_safe(path: str | Path) -> np.ndarray:
    arr = np.fromfile(str(path), dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(path)
    return gray


def prep(cfg, norm_mode, path: str, device):
    gray = _imread_gray_safe(path)
    rgb = np.stack([gray] * 3, -1)
    t = get_transforms(cfg, is_train=False, norm_mode=norm_mode)(image=rgb)["image"].unsqueeze(0).to(device)
    height, width = t.shape[-2:]
    disp = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
    return t, disp


def overlay(disp: np.ndarray, cam: np.ndarray) -> np.ndarray:
    base = np.stack([disp] * 3, -1)
    if not cam.any():
        return base
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    return (0.55 * base + 0.45 * heat).astype(np.uint8)


def read_mask(path: str, shape: tuple[int, int]) -> np.ndarray:
    mask = _imread_gray_safe(path)
    height, width = shape
    return cv2.resize((mask > 127).astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)


def select_cases(df: pd.DataFrame, n_correct_per_class: int = 2, n_wrong: int = 6) -> pd.DataFrame:
    """Ca đúng: 2/lớp, độ tự tin cao nhất, PID khác nhau. Ca sai: độ tự tin cao nhất (nhiều PID khác nhau trước)."""
    parts = []
    ok = df[df.label == df.pred].sort_values("conf", ascending=False)
    for c in sorted(df.label.unique()):
        sub = ok[ok.label == c].drop_duplicates("pid").head(n_correct_per_class)
        parts.append(sub.assign(kind="đúng"))
    bad = df[df.label != df.pred].sort_values("conf", ascending=False)
    first = bad.drop_duplicates("pid")
    rest = bad[~bad.index.isin(first.index)]
    parts.append(pd.concat([first, rest]).head(n_wrong).assign(kind="sai"))
    remaining = n_wrong - len(parts[-1])
    if remaining > 0:
        shown = pd.concat(parts).index
        low_conf = ok.drop(index=shown, errors="ignore").sort_values("conf").head(remaining)
        parts.append(low_conf.assign(kind="đúng, độ tin cậy thấp"))
    return pd.concat(parts).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dirs", nargs="+", required=True, help="Thư mục run (cần predictions_test.csv từ eval_cls.py)")
    ap.add_argument("--out", default="docs/figures/w4")
    ap.add_argument("--figures-only", action="store_true", help="Vẽ lại hình từ checkpoint, giữ kết quả định lượng đã lưu")
    ap.add_argument("--legacy-targets", action="store_true", help="Cấu hình cũ Giai đoạn 2 (để đối chiếu)")
    a = ap.parse_args()
    global LEGACY_TARGETS
    LEGACY_TARGETS = a.legacy_targets
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    man = None
    stats = {}
    all_preds = {}
    for rd in map(Path, a.run_dirs):
        model, cfg, names = load_run(rd, device)
        if man is None:
            manifest = pd.read_csv(cfg["paths"]["manifest"], keep_default_na=False)
            man = manifest.loc[(manifest.source_dataset == "figshare") & (manifest.split == "test")].set_index("image_id", verify_integrity=True)
        df = pd.read_csv(rd / "predictions_test.csv")
        df["image_id"] = df["image_id"].astype(str)
        if not df.image_id.is_unique or set(df.image_id) != set(man.index):
            raise ValueError(f"{rd}: dự đoán không khớp danh sách ảnh Figshare test đã khóa")
        locked = man.loc[df.image_id]
        if not np.array_equal(df.label.to_numpy(), locked.label_id.to_numpy()) or not np.array_equal(df.pid.to_numpy(), locked.patient_or_cluster_id.to_numpy()):
            raise ValueError(f"{rd}: nhãn hoặc PID không khớp manifest")
        all_preds[model.model_name] = df
        cam_fn = GradCAMPlusPlus(model)

        # (1) Lưới ca đúng/sai
        cases = select_cases(df)
        fig, axes = plt.subplots(3, 4, figsize=(13, 10.3))
        for ax, (_, r) in zip(axes.ravel(), cases.iterrows()):
            path = man.loc[str(r.image_id), "image_path"]
            x, disp = prep(cfg, model.norm_mode, path, device)
            cam, c, _ = cam_fn(x, int(r.pred))
            ax.imshow(overlay(disp, cam))
            cam_label = f"CAM lớp: {names[c]}" if cam.any() else "CAM rỗng"
            ax.set_title(f"[{r.kind}] thật={names[int(r.label)]}\ndự đoán={names[int(r.pred)]} ({r.conf:.2f})\n{cam_label} | PID {r.pid}", fontsize=8.5,
                         color="#1a7f37" if r.kind == "đúng" else "#c53030")
            ax.axis("off")
        for ax in list(axes.ravel())[len(cases):]:
            ax.axis("off")
        fig.suptitle(f"Grad-CAM++ — {model.model_name} (Figshare test theo PID) | Ca đúng theo lớp và ca sai hoặc độ tin cậy thấp", fontsize=10.5, fontweight="bold")
        plt.tight_layout()
        plt.savefig(out / f"gradcampp_{model.model_name}_cases.png", dpi=150)
        plt.close(fig)
        cases.drop(columns=[c for c in cases.columns if c.startswith("p") and c[1:].isdigit()]).to_csv(out / f"gradcampp_{model.model_name}_cases.csv", index=False)

        if a.figures_only:
            cam_fn.close()
            del cam_fn, model
            continue

        # (2) Định lượng với mask GT trên toàn bộ test: năng lượng CAM trong mask + pointing game
        eng, hit, area = [], [], []
        empty_cam_count = 0
        for _, r in df.iterrows():
            row = man.loc[str(r.image_id)]
            x, _ = prep(cfg, model.norm_mode, row["image_path"], device)
            cam, _, _ = cam_fn(x, int(r.pred))
            m = read_mask(row["mask_path"], cam.shape)
            eng.append(float(cam[m].sum() / (cam.sum() + 1e-8)))
            has_signal = bool(cam.any())
            empty_cam_count += int(not has_signal)
            hit.append(bool(has_signal and m[np.unravel_index(cam.argmax(), cam.shape)]))
            area.append(float(m.mean()))
        eng, hit, area = np.array(eng), np.array(hit), np.array(area)
        correct = (df.label == df.pred).to_numpy()
        stats[model.model_name] = {
            "n": int(len(df)),
            "pointing_game_hit_rate": round(float(hit.mean()), 4),
            "cam_energy_in_gt_mask_mean": round(float(eng.mean()), 4),
            "gt_mask_area_fraction_mean (chance level of energy)": round(float(area.mean()), 4),
            "empty_cam_count": empty_cam_count,
            "energy_in_mask_correct_mean": round(float(eng[correct].mean()), 4) if correct.any() else None,
            "energy_in_mask_wrong_mean": round(float(eng[~correct].mean()), 4) if (~correct).any() else None,
        }
        cam_fn.close()
        del cam_fn, model
        torch.cuda.empty_cache()

    if not a.figures_only:
        stats_json = json.dumps(stats, indent=2, ensure_ascii=False)
        (out / "gradcampp_quant_vs_gt_mask.json").write_text(stats_json, encoding="utf-8")
        print(stats_json, flush=True)
    if len(all_preds) < 2:
        return

    # (3) Hình so sánh 3 mô hình trên cùng ảnh
    names_models = list(all_preds)
    aligned_preds = {k: df.set_index("image_id") for k, df in all_preds.items()}
    base = aligned_preds[names_models[0]]
    nwrong = np.sum([(df.loc[base.index, "pred"] != base.label).to_numpy() for df in aligned_preds.values()], axis=0)
    ok_all = nwrong == 0
    cand_ok = base[ok_all].sort_values("conf", ascending=False).reset_index().drop_duplicates("label").head(3)
    cand_bad = base[nwrong > 0].assign(nwrong=nwrong[nwrong > 0]).sort_values(["nwrong", "conf"], ascending=False).reset_index().drop_duplicates("pid").head(5)
    shared = pd.concat([cand_ok.assign(kind="tất cả đúng"), cand_bad.assign(kind="≥1 mô hình sai")]).reset_index(drop=True)
    fig, axes = plt.subplots(len(shared), len(names_models) + 1, squeeze=False, figsize=(3.1 * (len(names_models) + 1), 3.0 * len(shared)))
    runs = {}
    for rd in map(Path, a.run_dirs):
        mdl, cfg, cn = load_run(rd, device)
        runs[mdl.model_name] = (mdl, cfg, cn, GradCAMPlusPlus(mdl))
    first_model, first_cfg, first_names, _ = runs[names_models[0]]
    for i, r in shared.iterrows():
        row = man.loc[str(r.image_id)]
        path = row["image_path"]
        _, gray = prep(first_cfg, first_model.norm_mode, path, device)
        mask = read_mask(row["mask_path"], gray.shape)
        axes[i, 0].imshow(gray, cmap="gray")
        axes[i, 0].contour(mask, levels=[0.5], colors=["#55ee88"], linewidths=1)
        axes[i, 0].set_title(f"{r.kind}\nthật={first_names[int(r.label)]} | PID {r.pid}\nviền mask GT", fontsize=8)
        axes[i, 0].axis("off")
        for j, k in enumerate(names_models, start=1):
            mdl, cfg, cn, cf = runs[k]
            x, disp = prep(cfg, mdl.norm_mode, path, device)
            pred = aligned_preds[k].loc[r.image_id]
            cam, c, _ = cf(x, int(pred.pred))
            axes[i, j].imshow(overlay(disp, cam))
            cam_label = "\nCAM rỗng" if not cam.any() else ""
            axes[i, j].set_title(f"{k}: dự đoán={cn[c]} ({pred.conf:.2f}){cam_label}", fontsize=8,
                                 color="#1a7f37" if c == int(r.label) else "#c53030")
            axes[i, j].axis("off")
    fig.suptitle("Grad-CAM++ trên cùng ảnh test, theo lớp dự đoán của mỗi mô hình", y=0.995, fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    plt.savefig(out / f"gradcampp_compare_{len(names_models)}models.png", dpi=140)
    plt.close(fig)
    for _, _, _, cam_fn in runs.values():
        cam_fn.close()


if __name__ == "__main__":
    main()

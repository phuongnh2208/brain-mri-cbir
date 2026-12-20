"""Giai đoạn 2 — Đánh giá toàn diện 3 mô hình phân loại (ResNet-50, ConvNeXt-Tiny, Swin-Tiny)
trên tập Figshare chính thức (Validation 458/34 PID & Test 455/37 PID).

Không sửa đổi dữ liệu gốc, manifest, split, hay trọng số checkpoint.
Không huấn luyện lại mô hình.
Xuất toàn bộ bảng CSV, dự đoán từng ảnh, JSON log và 13 hình 300 DPI (+ SVG) vào:
    outputs/thesis_experiments/02_classification/
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from data.dataset import build_dataloaders  # noqa: E402
from models.classifiers import build_classifier  # noqa: E402
from train.metrics_cls import compute_ece  # noqa: E402

OUT_DIR = ROOT / "outputs" / "thesis_experiments" / "02_classification"
TAB_DIR = OUT_DIR / "tables"
FIG_DIR = OUT_DIR / "figures"
PRED_DIR = OUT_DIR / "predictions"
LOG_DIR = OUT_DIR / "logs"

OFFICIAL_RUNS = {
    "resnet50": ROOT / "outputs/cls/resnet50_figshare_split_s42_main_20261206_161346",
    "convnext_tiny": ROOT / "outputs/cls/convnext_tiny_figshare_split_s42_20261212_204319",
    "swin_tiny": ROOT / "outputs/cls/swin_tiny_figshare_split_s42_20261212_210040",
}

DISPLAY_NAMES = {
    "resnet50": "ResNet-50",
    "convnext_tiny": "ConvNeXt-Tiny",
    "swin_tiny": "Swin-Tiny",
}

MODEL_COLORS = {
    "resnet50": "#1D4ED8",
    "convnext_tiny": "#0F766E",
    "swin_tiny": "#B45309",
}

CLASS_NAMES_VI = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "pituitary": "Pituitary",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def imread_gray(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    im = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {path}")
    return im


def save_fig(fig: plt.Figure, stem: str, save_svg: bool = True) -> list[str]:
    saved = []
    p_png = FIG_DIR / f"{stem}.png"
    fig.savefig(p_png, bbox_inches="tight", dpi=300)
    saved.append(str(p_png.relative_to(ROOT).as_posix()))
    if save_svg:
        p_svg = FIG_DIR / f"{stem}.svg"
        fig.savefig(p_svg, bbox_inches="tight")
        saved.append(str(p_svg.relative_to(ROOT).as_posix()))
    plt.close(fig)
    return saved


def inventory_all_checkpoints() -> pd.DataFrame:
    """Quét toàn bộ 13 thư mục trong outputs/cls/ và phân loại chính xác."""
    rows = []
    official_set = {p.name for p in OFFICIAL_RUNS.values()}
    for run_dir in sorted((ROOT / "outputs" / "cls").iterdir()):
        if not run_dir.is_dir():
            continue
        summ_p = run_dir / "summary.json"
        cfg_p = run_dir / "config_snapshot.yaml"
        ckpt_p = run_dir / "best_model.pt"
        if not summ_p.is_file():
            continue
        summ = json.loads(summ_p.read_text(encoding="utf-8"))
        cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}
        mname = summ.get("model_name", "unknown")
        smode = summ.get("split_info", {}).get("split_mode", "unknown")
        epochs_ran = int(summ.get("epochs_ran", 0))

        if run_dir.name in official_set:
            category = "official_standard"
        elif "SMOKE" in run_dir.name or epochs_ran <= 1:
            category = "smoke_test"
        elif "random" in smode or "leakage" in smode:
            category = "leakage_control_random"
        elif "dev_control_patient" in smode:
            category = "dev_control_patient"
        elif smode.startswith("cv5_"):
            category = "cross_validation_5fold"
        else:
            category = "other"

        mcfg = cfg.get("models", {}).get(mname, {}).get("cls", {})
        tcfg = cfg.get("train", {})
        aug = cfg.get("preprocess", {}).get("augment", {})
        rows.append({
            "run_dir": run_dir.name,
            "category": category,
            "used_for_official_eval": category == "official_standard",
            "model_name": mname,
            "split_mode": smode,
            "seed": summ.get("seed"),
            "best_epoch": summ.get("best_epoch"),
            "epochs_ran": epochs_ran,
            "lr": mcfg.get("lr"),
            "micro_batch": mcfg.get("micro_batch"),
            "accum_steps": mcfg.get("accum_steps"),
            "effective_batch_size": tcfg.get("effective_batch_size"),
            "optimizer": f"{tcfg.get('optimizer', {}).get('name', 'adamw')} (wd={tcfg.get('optimizer', {}).get('weight_decay')})",
            "loss": f"CrossEntropyLoss (label_smoothing={tcfg.get('label_smoothing')}, inverse_class_weights)",
            "augmentation": f"HFlip({aug.get('hflip_p')}), Rotate(±{aug.get('rotate_deg')}°), ShiftScale(±{aug.get('shift_scale')}), VFlip={aug.get('vertical_flip')}",
            "pretrained_weights": "timm ImageNet-1K",
            "ckpt_size_mb": round(ckpt_p.stat().st_size / (1024**2), 2) if ckpt_p.is_file() else None,
            "val_macro_f1_summary": (summ.get("val_metrics") or {}).get("macro_f1"),
            "test_acc_summary": (summ.get("test_metrics") or {}).get("accuracy"),
            "test_macro_f1_summary": (summ.get("test_metrics") or {}).get("macro_f1"),
        })
    return pd.DataFrame(rows)


def compute_full_metrics(probs: np.ndarray, labels: np.ndarray, class_names: list[str]) -> dict:
    preds = probs.argmax(axis=1)
    n = len(labels)
    correct = int((preds == labels).sum())
    incorrect = int(n - correct)
    acc = float(accuracy_score(labels, preds))
    bal_acc = float(balanced_accuracy_score(labels, preds))
    macro_p = float(precision_score(labels, preds, average="macro", zero_division=0))
    macro_r = float(recall_score(labels, preds, average="macro", zero_division=0))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(labels, preds, average="weighted", zero_division=0))
    roc_auc_macro = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
    ece, cal_bins = compute_ece(probs, labels, n_bins=15)
    cm = confusion_matrix(labels, preds, labels=list(range(len(class_names))))

    p_cls = precision_score(labels, preds, average=None, labels=list(range(len(class_names))), zero_division=0)
    r_cls = recall_score(labels, preds, average=None, labels=list(range(len(class_names))), zero_division=0)
    f1_cls = f1_score(labels, preds, average=None, labels=list(range(len(class_names))), zero_division=0)

    per_class = []
    for c_idx, cname in enumerate(class_names):
        y_bin = (labels == c_idx).astype(int)
        auc_c = float(roc_auc_score(y_bin, probs[:, c_idx]))
        ap_c = float(average_precision_score(y_bin, probs[:, c_idx]))
        per_class.append({
            "class_name": cname,
            "support": int(y_bin.sum()),
            "precision": round(float(p_cls[c_idx]), 4),
            "recall": round(float(r_cls[c_idx]), 4),
            "f1": round(float(f1_cls[c_idx]), 4),
            "roc_auc": round(auc_c, 4),
            "pr_auc": round(ap_c, 4),
        })

    return {
        "n_samples": n,
        "correct": correct,
        "incorrect": incorrect,
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "macro_roc_auc": round(roc_auc_macro, 4),
        "ece": round(float(ece), 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "calibration_bins": cal_bins,
    }


def patient_cluster_bootstrap_ci(
    df_pred: pd.DataFrame, class_names: list[str], n_boot: int = 1000, seed: int = 42
) -> dict[str, dict[str, float]]:
    """Tính khoảng tin cậy 95% bằng bootstrap theo cấp bệnh nhân (PID)."""
    rng = np.random.default_rng(seed)
    pids = sorted(df_pred["patient_id"].unique())
    pid_groups = {
        pid: (
            g["gt_id"].to_numpy(),
            g[[f"p_{c}" for c in class_names]].to_numpy(),
        )
        for pid, g in df_pred.groupby("patient_id")
    }
    n_pids = len(pids)
    accs, mf1s, baccs, eces = [], [], [], []
    for _ in range(n_boot):
        sampled_pids = rng.choice(pids, size=n_pids, replace=True)
        ys = np.concatenate([pid_groups[p][0] for p in sampled_pids])
        ps = np.concatenate([pid_groups[p][1] for p in sampled_pids], axis=0)
        preds = ps.argmax(axis=1)
        accs.append(accuracy_score(ys, preds))
        mf1s.append(f1_score(ys, preds, average="macro", zero_division=0))
        baccs.append(balanced_accuracy_score(ys, preds))
        ece_v, _ = compute_ece(ps, ys, n_bins=15)
        eces.append(ece_v)

    def ci95(arr):
        a = np.asarray(arr, dtype=float)
        return {
            "mean": round(float(a.mean()), 4),
            "ci_low": round(float(np.percentile(a, 2.5)), 4),
            "ci_high": round(float(np.percentile(a, 97.5)), 4),
        }

    return {
        "n_boot": n_boot,
        "n_patients": n_pids,
        "accuracy": ci95(accs),
        "macro_f1": ci95(mf1s),
        "balanced_accuracy": ci95(baccs),
        "ece": ci95(eces),
    }


@torch.inference_mode()
def evaluate_checkpoint(
    model_name: str, run_dir: Path, device: torch.device
) -> tuple[dict, pd.DataFrame, pd.DataFrame, dict]:
    cfg = yaml.safe_load((run_dir / "config_snapshot.yaml").read_text(encoding="utf-8"))
    summ = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    ckpt_path = run_dir / "best_model.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = build_classifier(ckpt["model_name"], ckpt["num_classes"], cfg, pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ckpt_mb = round(ckpt_path.stat().st_size / (1024**2), 2)

    mcfg = cfg["models"][model_name]["cls"]
    _, val_loader, test_loader, split_info = build_dataloaders(
        cfg=cfg,
        source="figshare",
        split_col="split",
        norm_mode=model.norm_mode,
        batch_size=int(mcfg["micro_batch"]),
        task="cls",
        seed=int(summ["seed"]),
        num_workers=0,
    )
    assert split_info["train_samples"] == 2151 and split_info["val_samples"] == 458 and split_info["test_samples"] == 455
    assert split_info["train_pids"] == 162 and split_info["val_pids"] == 34 and split_info["test_pids"] == 37

    class_names = list(ckpt["class_names"])

    # Warm-up 1 batch
    first_batch = next(iter(val_loader))["image"].to(device)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        _ = model(first_batch)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    def run_loader(loader):
        rows = []
        t_start = time.perf_counter()
        for batch in loader:
            x = batch["image"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(x)
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            for i in range(len(probs)):
                gt = int(batch["label"][i])
                pred = int(probs[i].argmax())
                rows.append({
                    "image_id": str(batch["image_id"][i]),
                    "patient_id": str(batch["pid"][i]),
                    "gt_id": gt,
                    "ground_truth": class_names[gt],
                    "pred_id": pred,
                    "predicted_label": class_names[pred],
                    "confidence": round(float(probs[i].max()), 6),
                    "is_correct": bool(pred == gt),
                    **{f"p_{class_names[c]}": round(float(probs[i, c]), 6) for c in range(len(class_names))},
                })
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return pd.DataFrame(rows), elapsed_ms

    df_val, val_ms = run_loader(val_loader)
    df_test, test_ms = run_loader(test_loader)

    # Also measure single-image latency (batch=1) on 50 iterations for realistic clinical inference timing
    single_x = first_batch[:1]
    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(50):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            _ = model(single_x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    single_ms = ((time.perf_counter() - t1) * 1000.0) / 50.0

    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 4) if device.type == "cuda" else 0.0

    val_probs = df_val[[f"p_{c}" for c in class_names]].to_numpy()
    val_labels = df_val["gt_id"].to_numpy()
    test_probs = df_test[[f"p_{c}" for c in class_names]].to_numpy()
    test_labels = df_test["gt_id"].to_numpy()

    val_m = compute_full_metrics(val_probs, val_labels, class_names)
    test_m = compute_full_metrics(test_probs, test_labels, class_names)

    val_ci = patient_cluster_bootstrap_ci(df_val, class_names, n_boot=1000, seed=42)
    test_ci = patient_cluster_bootstrap_ci(df_test, class_names, n_boot=1000, seed=42)

    complexity = {
        "model": model_name,
        "display_name": DISPLAY_NAMES[model_name],
        "total_params": total_params,
        "total_params_m": round(total_params / 1e6, 2),
        "trainable_params": trainable_params,
        "checkpoint_size_mb": ckpt_mb,
        "best_epoch": int(ckpt["epoch"]),
        "epochs_ran": int(summ["epochs_ran"]),
        "train_time_sec": summ.get("train_time_sec"),
        "val_batch_latency_ms_per_img": round(val_ms / len(df_val), 3),
        "test_batch_latency_ms_per_img": round(test_ms / len(df_test), 3),
        "single_image_latency_ms": round(single_ms, 3),
        "test_throughput_img_per_sec": round(len(df_test) / (test_ms / 1000.0), 1),
        "inference_peak_vram_gb": peak_vram_gb,
        "train_peak_vram_gb_summary": summ.get("peak_vram_gb"),
    }

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return (
        {
            "val": val_m,
            "test": test_m,
            "val_ci95": val_ci,
            "test_ci95": test_ci,
            "summary_ref": {
                "val_acc": summ["val_metrics"]["accuracy"],
                "val_macro_f1": summ["val_metrics"]["macro_f1"],
                "test_acc": summ["test_metrics"]["accuracy"],
                "test_macro_f1": summ["test_metrics"]["macro_f1"],
                "test_ece": summ["test_metrics"]["ece"],
            },
        },
        df_val,
        df_test,
        complexity,
    )


# ======================== 13 PUBLICATION FIGURES ========================


def plot_all_figures(
    results: dict,
    preds_test: dict[str, pd.DataFrame],
    histories: dict[str, pd.DataFrame],
    complexities: dict[str, dict],
    combined_test: pd.DataFrame,
    manifest_df: pd.DataFrame,
    class_names: list[str],
) -> list[str]:
    saved_files = []
    models = ["resnet50", "convnext_tiny", "swin_tiny"]
    cls_labels = [CLASS_NAMES_VI[c] for c in class_names]

    # 1. Confusion Matrix (Counts)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=300)
    for ax, m in zip(axes, models):
        cm = np.array(results[m]["test"]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(cm.max(), 1))
        ax.set_title(
            f"{DISPLAY_NAMES[m]}\nAcc = {results[m]['test']['accuracy']*100:.2f}% | F1 = {results[m]['test']['macro_f1']*100:.2f}%",
            fontsize=10, fontweight="bold", pad=8,
        )
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(cls_labels, fontsize=9)
        ax.set_yticklabels(cls_labels, fontsize=9)
        ax.set_xlabel("Nhãn dự đoán", fontsize=9)
        if m == "resnet50":
            ax.set_ylabel("Nhãn thực tế", fontsize=9)
        ax.grid(False)
        thr = cm.max() * 0.55
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11, fontweight="bold",
                        color="white" if cm[i, j] > thr else "#0F172A")
    fig.suptitle("Ma trận nhầm lẫn (Số lượng ảnh) trên tập Test Figshare (N = 455 / 37 bệnh nhân)", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    saved_files += save_fig(fig, "fig01_confusion_matrix_counts", save_svg=True)

    # 2. Confusion Matrix (Normalized %)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=300)
    for ax, m in zip(axes, models):
        cm = np.array(results[m]["test"]["confusion_matrix"], dtype=float)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) * 100.0
        ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
        ax.set_title(f"{DISPLAY_NAMES[m]} (Chuẩn hóa theo hàng %)", fontsize=10, fontweight="bold", pad=8)
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(cls_labels, fontsize=9)
        ax.set_yticklabels(cls_labels, fontsize=9)
        ax.set_xlabel("Nhãn dự đoán", fontsize=9)
        if m == "resnet50":
            ax.set_ylabel("Nhãn thực tế", fontsize=9)
        ax.grid(False)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm_norm[i, j]:.1f}%\n({int(cm[i, j])})", ha="center", va="center", fontsize=9, fontweight="bold",
                        color="white" if cm_norm[i, j] > 55 else "#0F172A")
    fig.suptitle("Ma trận nhầm lẫn chuẩn hóa (%) trên tập Test Figshare", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    saved_files += save_fig(fig, "fig02_confusion_matrix_normalized", save_svg=True)

    # 3. Training & Validation Loss
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.1), dpi=300, sharey=True)
    for ax, m in zip(axes, models):
        h = histories[m]
        be = complexities[m]["best_epoch"]
        ax.plot(h["epoch"], h["train_loss"], label="Train Loss", color="#1D4ED8", linewidth=1.8)
        ax.plot(h["epoch"], h["val_loss"], label="Val Loss", color="#DC2626", linewidth=1.8, linestyle="--")
        ax.axvline(be, color="#0F766E", linestyle=":", linewidth=1.3, label=f"Best epoch ({be})")
        ax.set_title(DISPLAY_NAMES[m], fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Epoch", fontsize=9)
        if m == "resnet50":
            ax.set_ylabel("Loss (Cross-Entropy)", fontsize=9)
        ax.legend(fontsize=8, frameon=True)
    fig.suptitle("Đường cong Training Loss và Validation Loss theo Epoch (từ history.csv thực tế)", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    saved_files += save_fig(fig, "fig03_train_val_loss", save_svg=True)

    # 4. Validation Accuracy by Epoch (note: train_acc not recorded in history.csv)
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    for m in models:
        h = histories[m]
        be = complexities[m]["best_epoch"]
        best_acc = float(h.loc[h["epoch"] == be, "val_acc"].iloc[0]) * 100.0
        ax.plot(h["epoch"], h["val_acc"] * 100.0, label=f"{DISPLAY_NAMES[m]} (Best ep {be}: {best_acc:.2f}%)",
                color=MODEL_COLORS[m], linewidth=2.0)
        ax.scatter([be], [best_acc], color=MODEL_COLORS[m], s=42, zorder=5)
    ax.set_title("Validation Accuracy theo Epoch trên tập Validation Figshare\n(Lưu ý: history.csv chỉ ghi nhận val_acc, không lưu train_acc)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=9.5)
    ax.set_ylabel("Validation Accuracy (%)", fontsize=9.5)
    ax.set_ylim(35, 102)
    ax.legend(fontsize=9, frameon=True, loc="lower right")
    fig.tight_layout()
    saved_files += save_fig(fig, "fig04_train_val_accuracy", save_svg=True)

    # 5. Macro-F1 by Epoch
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    for m in models:
        h = histories[m]
        be = complexities[m]["best_epoch"]
        best_f1 = float(h.loc[h["epoch"] == be, "val_macro_f1"].iloc[0]) * 100.0
        ax.plot(h["epoch"], h["val_macro_f1"] * 100.0, label=f"{DISPLAY_NAMES[m]} (Best ep {be}: {best_f1:.2f}%)",
                color=MODEL_COLORS[m], linewidth=2.0)
        ax.scatter([be], [best_f1], color=MODEL_COLORS[m], s=42, zorder=5)
    ax.set_title("Validation Macro-F1 theo Epoch (Tiêu chí chọn checkpoint tốt nhất)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=9.5)
    ax.set_ylabel("Validation Macro-F1 (%)", fontsize=9.5)
    ax.set_ylim(35, 102)
    ax.legend(fontsize=9, frameon=True, loc="lower right")
    fig.tight_layout()
    saved_files += save_fig(fig, "fig05_macro_f1_by_epoch", save_svg=True)

    # 6. ROC Curve per Class (Test)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=300)
    for c_idx, (ax, cname) in enumerate(zip(axes, class_names)):
        ax.plot([0, 1], [0, 1], color="#94A3B8", linestyle=":", linewidth=1.1)
        for m in models:
            dfp = preds_test[m]
            y_bin = (dfp["gt_id"].to_numpy() == c_idx).astype(int)
            score = dfp[f"p_{cname}"].to_numpy()
            fpr, tpr, _ = roc_curve(y_bin, score)
            auc_v = roc_auc_score(y_bin, score)
            ax.plot(fpr, tpr, color=MODEL_COLORS[m], linewidth=2.0, label=f"{DISPLAY_NAMES[m]} (AUC={auc_v:.4f})")
        ax.set_title(f"ROC Curve — {CLASS_NAMES_VI[cname]}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("False Positive Rate", fontsize=9)
        if c_idx == 0:
            ax.set_ylabel("True Positive Rate", fontsize=9)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle("Đường cong ROC từng loại khối u trên tập Test Figshare", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    saved_files += save_fig(fig, "fig06_roc_curves_per_class", save_svg=True)

    # 7. Precision-Recall Curve per Class (Test)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), dpi=300)
    for c_idx, (ax, cname) in enumerate(zip(axes, class_names)):
        for m in models:
            dfp = preds_test[m]
            y_bin = (dfp["gt_id"].to_numpy() == c_idx).astype(int)
            score = dfp[f"p_{cname}"].to_numpy()
            prec, rec, _ = precision_recall_curve(y_bin, score)
            ap_v = average_precision_score(y_bin, score)
            ax.plot(rec, prec, color=MODEL_COLORS[m], linewidth=2.0, label=f"{DISPLAY_NAMES[m]} (AP={ap_v:.4f})")
        ax.set_title(f"PR Curve — {CLASS_NAMES_VI[cname]}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Recall", fontsize=9)
        if c_idx == 0:
            ax.set_ylabel("Precision", fontsize=9)
        ax.set_ylim(0.4, 1.03)
        ax.legend(fontsize=8, loc="lower left")
    fig.suptitle("Đường cong Precision–Recall từng loại khối u trên tập Test Figshare", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    saved_files += save_fig(fig, "fig07_pr_curves_per_class", save_svg=True)

    # 8. Model Comparison: Test Accuracy, Macro-F1, Balanced Acc with 95% Patient-Bootstrap CI
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=300)
    metrics_keys = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("balanced_accuracy", "Balanced Acc")]
    x = np.arange(len(metrics_keys))
    w = 0.25
    for i, m in enumerate(models):
        vals = [results[m]["test"][k] * 100.0 for k, _ in metrics_keys]
        err_lo = [(results[m]["test"][k] - results[m]["test_ci95"][k]["ci_low"]) * 100.0 for k, _ in metrics_keys]
        err_hi = [(results[m]["test_ci95"][k]["ci_high"] - results[m]["test"][k]) * 100.0 for k, _ in metrics_keys]
        err_lo = [max(0.0, e) for e in err_lo]
        err_hi = [max(0.0, e) for e in err_hi]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, yerr=[err_lo, err_hi], capsize=4,
                      label=DISPLAY_NAMES[m], color=MODEL_COLORS[m], alpha=0.92, error_kw={"elinewidth": 1.1, "ecolor": "#334155"})
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics_keys], fontsize=10)
    ax.set_ylabel("Phần trăm (%)", fontsize=9.5)
    ax.set_ylim(72, 102)
    ax.set_title("So sánh Hiệu năng 3 Mô hình trên tập Test Figshare (kèm 95% CI Bootstrap theo bệnh nhân)", fontsize=11, fontweight="bold")
    ax.legend(fontsize=9)
    fig.tight_layout()
    saved_files += save_fig(fig, "fig08_model_comparison_acc_f1", save_svg=True)

    # 9. Per-Class F1 Comparison
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=300)
    x = np.arange(len(class_names))
    w = 0.25
    for i, m in enumerate(models):
        f1s = [row["f1"] * 100.0 for row in results[m]["test"]["per_class"]]
        bars = ax.bar(x + (i - 1) * w, f1s, width=w, label=DISPLAY_NAMES[m], color=MODEL_COLORS[m])
        for b, v in zip(bars, f1s):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cls_labels, fontsize=10)
    ax.set_ylabel("F1-Score (%)", fontsize=9.5)
    ax.set_ylim(70, 102)
    ax.set_title("So sánh F1-Score từng loại khối u trên tập Test Figshare", fontsize=11.5, fontweight="bold")
    ax.legend(fontsize=9)
    fig.tight_layout()
    saved_files += save_fig(fig, "fig09_per_class_f1_comparison", save_svg=True)

    # 10. Validation vs Test Gap
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)
    x = np.arange(len(models))
    w = 0.34
    for ax, metric, title in [(ax1, "accuracy", "Accuracy (%)"), (ax2, "macro_f1", "Macro-F1 (%)")]:
        val_v = [results[m]["val"][metric] * 100.0 for m in models]
        test_v = [results[m]["test"][metric] * 100.0 for m in models]
        b1 = ax.bar(x - w / 2, val_v, width=w, label="Validation (458 ảnh / 34 PID)", color="#0F766E")
        b2 = ax.bar(x + w / 2, test_v, width=w, label="Test (455 ảnh / 37 PID)", color="#1D4ED8")
        for i in range(len(models)):
            gap = val_v[i] - test_v[i]
            ax.text(x[i] - w / 2, val_v[i] + 0.6, f"{val_v[i]:.2f}%", ha="center", fontsize=8.2, fontweight="bold")
            ax.text(x[i] + w / 2, test_v[i] + 0.6, f"{test_v[i]:.2f}%", ha="center", fontsize=8.2, fontweight="bold")
            ax.text(x[i], 76.5, f"Δ = -{gap:.2f}%", ha="center", fontsize=8.5, fontweight="bold", color="#B91C1C",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="#FEF2F2", edgecolor="#FECACA"))
        ax.set_xticks(x)
        ax.set_xticklabels([DISPLAY_NAMES[m] for m in models], fontsize=9.5)
        ax.set_ylabel(title, fontsize=9.5)
        ax.set_ylim(72, 105)
        ax.set_title(f"So sánh Validation vs Test — {title}", fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8.2, loc="upper right")
    fig.suptitle("Khoảng cách Hiệu năng giữa Validation và Test trên cùng split tách bệnh nhân", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    saved_files += save_fig(fig, "fig10_val_vs_test_gap", save_svg=True)

    # 11. Inference Latency vs Parameters & Checkpoint Size
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5), dpi=300)
    params_m = [complexities[m]["total_params_m"] for m in models]
    lat_single = [complexities[m]["single_image_latency_ms"] for m in models]
    lat_batch = [complexities[m]["test_batch_latency_ms_per_img"] for m in models]
    ckpt_mb = [complexities[m]["checkpoint_size_mb"] for m in models]

    for i, m in enumerate(models):
        ax1.scatter(params_m[i], lat_single[i], s=ckpt_mb[i] * 2.2, color=MODEL_COLORS[m], alpha=0.85, edgecolors="#0F172A", linewidth=1.2)
        ax1.annotate(f"{DISPLAY_NAMES[m]}\n({params_m[i]}M | {lat_single[i]:.2f} ms)",
                     (params_m[i], lat_single[i]), textcoords="offset points", xytext=(0, 12), ha="center", fontsize=8.5, fontweight="bold")
    ax1.set_xlabel("Số lượng tham số (Triệu)", fontsize=9.5)
    ax1.set_ylabel("Độ trễ suy luận 1 ảnh FP16 (ms/ảnh)", fontsize=9.5)
    ax1.set_title("Độ trễ suy luận (batch=1) vs Số tham số\n(Kích thước điểm tỷ lệ dung lượng checkpoint)", fontsize=10, fontweight="bold")
    ax1.set_xlim(min(params_m) - 2, max(params_m) + 2)
    ax1.set_ylim(0, max(lat_single) * 1.45)

    x = np.arange(len(models))
    w = 0.34
    ax2.bar(x - w / 2, lat_single, width=w, label="Batch=1 (ms/ảnh)", color="#1D4ED8")
    ax2.bar(x + w / 2, lat_batch, width=w, label="Batch=16 (ms/ảnh)", color="#0D9488")
    for i in range(len(models)):
        ax2.text(x[i] - w / 2, lat_single[i] + 0.15, f"{lat_single[i]:.2f}", ha="center", fontsize=8.2, fontweight="bold")
        ax2.text(x[i] + w / 2, lat_batch[i] + 0.15, f"{lat_batch[i]:.2f}", ha="center", fontsize=8.2, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{DISPLAY_NAMES[m]}\n({ckpt_mb[i]} MB)" for i, m in enumerate(models)], fontsize=9)
    ax2.set_ylabel("Thời gian suy luận (ms/ảnh)", fontsize=9.5)
    ax2.set_title("So sánh Thời gian suy luận RTX 3050 (FP16)", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, max(lat_single) * 1.3)
    ax2.legend(fontsize=8.5)
    fig.tight_layout()
    saved_files += save_fig(fig, "fig11_inference_latency_vs_params", save_svg=True)

    # 12. Reliability Diagram (15 bins)
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3), dpi=300)
    for ax, m in zip(axes, models):
        bins = results[m]["test"]["calibration_bins"]
        ece_v = results[m]["test"]["ece"]
        accs = bins["bin_accs"]
        n_b = len(accs)
        edges = np.linspace(0, 1, n_b + 1)
        centers = (edges[:-1] + edges[1:]) / 2.0
        width = 1.0 / n_b * 0.85

        ax.plot([0, 1], [0, 1], color="#64748B", linestyle="--", linewidth=1.2, label="Hiệu chuẩn lý tưởng")
        ax.bar(centers, accs, width=width, color=MODEL_COLORS[m], alpha=0.8, edgecolor="#0F172A", linewidth=0.5, label="Độ chính xác thực tế")
        ax.set_title(f"{DISPLAY_NAMES[m]}\nTest ECE = {ece_v:.4f}", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Độ tin cậy dự đoán (Confidence)", fontsize=9)
        if m == "resnet50":
            ax.set_ylabel("Độ chính xác thực tế (Accuracy)", fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Biểu đồ Hiệu chuẩn (Reliability Diagram — 15 bins) trên tập Test Figshare", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    saved_files += save_fig(fig, "fig12_reliability_diagram", save_svg=True)

    # 13. Real MRI Error Analysis Cases (showing all 3 models on each image)
    id_to_path = dict(zip(manifest_df["image_id"], manifest_df["image_path"]))
    all_wrong = combined_test[~combined_test["resnet50_ok"] & ~combined_test["convnext_tiny_ok"] & ~combined_test["swin_tiny_ok"]]
    disagree = combined_test[
        (combined_test["resnet50_pred"] != combined_test["convnext_tiny_pred"])
        | (combined_test["resnet50_pred"] != combined_test["swin_tiny_pred"])
    ]
    high_conf_wrong = combined_test[
        ((~combined_test["resnet50_ok"]) & (combined_test["resnet50_conf"] >= 0.90))
        | ((~combined_test["convnext_tiny_ok"]) & (combined_test["convnext_tiny_conf"] >= 0.90))
        | ((~combined_test["swin_tiny_ok"]) & (combined_test["swin_tiny_conf"] >= 0.90))
    ].sort_values("mean_conf", ascending=False)
    low_conf_ok = combined_test[
        (combined_test["resnet50_ok"] & (combined_test["resnet50_conf"] < 0.70))
        | (combined_test["convnext_tiny_ok"] & (combined_test["convnext_tiny_conf"] < 0.70))
        | (combined_test["swin_tiny_ok"] & (combined_test["swin_tiny_conf"] < 0.70))
    ].sort_values("min_conf", ascending=True)

    categories = [
        ("Cả 3 mô hình cùng sai", all_wrong.head(2)),
        ("3 mô hình bất đồng dự đoán", disagree.head(2)),
        ("Dự đoán sai nhưng tin cậy cao (≥ 90%)", high_conf_wrong.head(2)),
        ("Dự đoán đúng nhưng tin cậy thấp (< 70%)", low_conf_ok.head(2)),
    ]

    fig, axes = plt.subplots(4, 2, figsize=(11.5, 16.0), dpi=300)
    for r_i, (cat_title, sub_df) in enumerate(categories):
        for c_i in range(2):
            ax = axes[r_i, c_i]
            if c_i >= len(sub_df):
                ax.axis("off")
                continue
            row = sub_df.iloc[c_i]
            im = imread_gray(ROOT / id_to_path[row["image_id"]])
            ax.imshow(im, cmap="gray")
            ax.set_xticks([])
            ax.set_yticks([])
            gt_s = CLASS_NAMES_VI[row["ground_truth"]]
            r_tag = f"R50: {CLASS_NAMES_VI[row['resnet50_pred']]} ({row['resnet50_conf']*100:.1f}%) {'✓' if row['resnet50_ok'] else '✗'}"
            c_tag = f"CNX: {CLASS_NAMES_VI[row['convnext_tiny_pred']]} ({row['convnext_tiny_conf']*100:.1f}%) {'✓' if row['convnext_tiny_ok'] else '✗'}"
            s_tag = f"Swin: {CLASS_NAMES_VI[row['swin_tiny_pred']]} ({row['swin_tiny_conf']*100:.1f}%) {'✓' if row['swin_tiny_ok'] else '✗'}"
            ax.set_title(
                f"[{cat_title}]\n{row['image_id']} ({row['patient_id']}) | GT: {gt_s}",
                fontsize=8.8, fontweight="bold", pad=5,
            )
            ax.set_xlabel(f"{r_tag}\n{c_tag}   |   {s_tag}", fontsize=7.8, color="#1E293B")

    fig.suptitle("Minh họa Phân tích Sai số trên Ảnh MRI Test thực tế (Đối chiếu đồng thời 3 mô hình)", fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout()
    saved_files += save_fig(fig, "fig13_error_analysis_mri_cases", save_svg=False)

    return saved_files


def main() -> None:
    for d in (OUT_DIR, TAB_DIR, FIG_DIR, PRED_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage 2] Running on device: {device}", flush=True)

    # Part II: Checkpoint Inventory
    inv_df = inventory_all_checkpoints()
    inv_df.to_csv(TAB_DIR / "01_checkpoint_inventory.csv", index=False)

    # Manifest verification & slice-per-patient distribution (Part III & VII)
    manifest_df = pd.read_csv(ROOT / "data/processed/master_manifest.csv", keep_default_na=False)
    fig_df = manifest_df[manifest_df["source_dataset"] == "figshare"]
    slice_rows = []
    for sp in ("train", "val", "test"):
        sub = fig_df[fig_df["split"] == sp]
        vc = sub.groupby("patient_or_cluster_id").size()
        top5 = vc.sort_values(ascending=False).head(5).to_dict()
        slice_rows.append({
            "split": sp,
            "n_images": int(len(sub)),
            "n_patients": int(len(vc)),
            "slices_min": int(vc.min()),
            "slices_median": float(vc.median()),
            "slices_mean": round(float(vc.mean()), 2),
            "slices_std": round(float(vc.std()), 2),
            "slices_max": int(vc.max()),
            "top5_largest_patients": json.dumps(top5, ensure_ascii=False),
        })
    pd.DataFrame(slice_rows).to_csv(TAB_DIR / "02_slice_per_patient_distribution.csv", index=False)

    # Part III & IV: Evaluate 3 official checkpoints
    results = {}
    preds_val, preds_test = {}, {}
    complexities = {}
    histories = {}

    cls_metric_rows = []
    per_class_rows = []
    gap_rows = []
    ref_check_rows = []

    class_names = ["glioma", "meningioma", "pituitary"]

    for mname, run_dir in OFFICIAL_RUNS.items():
        print(f"[Stage 2] Evaluating official checkpoint: {mname} ({run_dir.name})...", flush=True)
        res, df_v, df_t, comp = evaluate_checkpoint(mname, run_dir, device)
        results[mname] = res
        preds_val[mname] = df_v
        preds_test[mname] = df_t
        complexities[mname] = comp
        histories[mname] = pd.read_csv(run_dir / "history.csv")

        df_v.to_csv(PRED_DIR / f"{mname}_val.csv", index=False)
        df_t.to_csv(PRED_DIR / f"{mname}_test.csv", index=False)

        for sp_tag in ("val", "test"):
            m = res[sp_tag]
            ci = res[f"{sp_tag}_ci95"]
            cls_metric_rows.append({
                "model": mname,
                "display_name": DISPLAY_NAMES[mname],
                "split": sp_tag,
                "n_samples": m["n_samples"],
                "correct": m["correct"],
                "incorrect": m["incorrect"],
                "accuracy": m["accuracy"],
                "acc_ci95_low": ci["accuracy"]["ci_low"],
                "acc_ci95_high": ci["accuracy"]["ci_high"],
                "balanced_accuracy": m["balanced_accuracy"],
                "macro_precision": m["macro_precision"],
                "macro_recall": m["macro_recall"],
                "macro_f1": m["macro_f1"],
                "macro_f1_ci95_low": ci["macro_f1"]["ci_low"],
                "macro_f1_ci95_high": ci["macro_f1"]["ci_high"],
                "weighted_f1": m["weighted_f1"],
                "macro_roc_auc": m["macro_roc_auc"],
                "ece": m["ece"],
                "ece_ci95_low": ci["ece"]["ci_low"],
                "ece_ci95_high": ci["ece"]["ci_high"],
            })
            for pc in m["per_class"]:
                per_class_rows.append({
                    "model": mname,
                    "display_name": DISPLAY_NAMES[mname],
                    "split": sp_tag,
                    **pc,
                })

        gap_rows.append({
            "model": mname,
            "display_name": DISPLAY_NAMES[mname],
            "best_epoch": comp["best_epoch"],
            "val_acc": res["val"]["accuracy"],
            "test_acc": res["test"]["accuracy"],
            "gap_acc": round(res["val"]["accuracy"] - res["test"]["accuracy"], 4),
            "val_macro_f1": res["val"]["macro_f1"],
            "test_macro_f1": res["test"]["macro_f1"],
            "gap_macro_f1": round(res["val"]["macro_f1"] - res["test"]["macro_f1"], 4),
            "val_ece": res["val"]["ece"],
            "test_ece": res["test"]["ece"],
            "gap_ece": round(res["val"]["ece"] - res["test"]["ece"], 4),
        })

        ref = res["summary_ref"]
        ref_check_rows.append({
            "model": mname,
            "recomputed_val_macro_f1": res["val"]["macro_f1"],
            "summary_val_macro_f1": ref["val_macro_f1"],
            "diff_val_macro_f1": round(res["val"]["macro_f1"] - ref["val_macro_f1"], 6),
            "recomputed_test_acc": res["test"]["accuracy"],
            "summary_test_acc": ref["test_acc"],
            "diff_test_acc": round(res["test"]["accuracy"] - ref["test_acc"], 6),
            "recomputed_test_macro_f1": res["test"]["macro_f1"],
            "summary_test_macro_f1": ref["test_macro_f1"],
            "diff_test_macro_f1": round(res["test"]["macro_f1"] - ref["test_macro_f1"], 6),
        })

    pd.DataFrame(cls_metric_rows).to_csv(OUT_DIR / "classification_metrics.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(OUT_DIR / "per_class_metrics.csv", index=False)
    pd.DataFrame(list(complexities.values())).to_csv(OUT_DIR / "model_complexity.csv", index=False)
    pd.DataFrame(gap_rows).to_csv(OUT_DIR / "validation_test_gap.csv", index=False)
    pd.DataFrame(ref_check_rows).to_csv(TAB_DIR / "03_reference_crosscheck.csv", index=False)

    # Part VI: Combined Error Analysis & Patient Error Analysis
    base = preds_test["resnet50"][["image_id", "patient_id", "gt_id", "ground_truth"]].copy()
    for mname in OFFICIAL_RUNS:
        dfp = preds_test[mname]
        base[f"{mname}_pred"] = dfp["predicted_label"].values
        base[f"{mname}_conf"] = dfp["confidence"].values
        base[f"{mname}_ok"] = dfp["is_correct"].values
    base["n_models_correct"] = base["resnet50_ok"].astype(int) + base["convnext_tiny_ok"].astype(int) + base["swin_tiny_ok"].astype(int)
    base["mean_conf"] = base[["resnet50_conf", "convnext_tiny_conf", "swin_tiny_conf"]].mean(axis=1).round(4)
    base["min_conf"] = base[["resnet50_conf", "convnext_tiny_conf", "swin_tiny_conf"]].min(axis=1).round(4)
    base.to_csv(PRED_DIR / "all_models_test_comparison.csv", index=False)

    # Patient-level error analysis (37 Test PIDs)
    pat_rows = []
    for pid, g in base.groupby("patient_id"):
        n_sl = len(g)
        r_err = int((~g["resnet50_ok"]).sum())
        c_err = int((~g["convnext_tiny_ok"]).sum())
        s_err = int((~g["swin_tiny_ok"]).sum())
        all3_err = int((g["n_models_correct"] == 0).sum())
        pat_rows.append({
            "patient_id": pid,
            "ground_truth_class": g["ground_truth"].iloc[0],
            "n_slices": n_sl,
            "resnet50_errors": r_err,
            "convnext_tiny_errors": c_err,
            "swin_tiny_errors": s_err,
            "total_model_errors": r_err + c_err + s_err,
            "all_3_models_wrong_slices": all3_err,
            "mean_error_rate_pct": round(100.0 * (r_err + c_err + s_err) / (3 * n_sl), 2),
        })
    pat_df = pd.DataFrame(pat_rows).sort_values(["total_model_errors", "mean_error_rate_pct"], ascending=False)
    pat_df.to_csv(OUT_DIR / "patient_error_analysis.csv", index=False)

    # Error summary stats
    all3_wrong = base[base["n_models_correct"] == 0]
    disagree = base[(base["resnet50_pred"] != base["convnext_tiny_pred"]) | (base["resnet50_pred"] != base["swin_tiny_pred"])]
    hc_wrong = {
        m: int(((~base[f"{m}_ok"]) & (base[f"{m}_conf"] >= 0.90)).sum()) for m in OFFICIAL_RUNS
    }
    lc_ok = {
        m: int((base[f"{m}_ok"] & (base[f"{m}_conf"] < 0.70)).sum()) for m in OFFICIAL_RUNS
    }

    # Most confused class pair (aggregated across 3 models on Test)
    cm_sum = sum(np.array(results[m]["test"]["confusion_matrix"]) for m in OFFICIAL_RUNS)
    off_diag = []
    for i in range(3):
        for j in range(3):
            if i != j:
                off_diag.append({"true": class_names[i], "pred": class_names[j], "total_errors_3models": int(cm_sum[i, j])})
    off_diag.sort(key=lambda x: -x["total_errors_3models"])

    # Generate all 13 figures
    print("[Stage 2] Generating 13 publication figures (300 DPI PNG + SVG)...", flush=True)
    figs_saved = plot_all_figures(results, preds_test, histories, complexities, base, manifest_df, class_names)

    # Save full JSON summary log
    summary_log = {
        "official_runs": {k: str(v.relative_to(ROOT).as_posix()) for k, v in OFFICIAL_RUNS.items()},
        "reference_crosscheck": ref_check_rows,
        "validation_test_gap": gap_rows,
        "complexity": complexities,
        "error_analysis_summary": {
            "all_3_models_wrong_count": int(len(all3_wrong)),
            "all_3_models_wrong_pids": all3_wrong["patient_id"].value_counts().to_dict(),
            "disagreement_count": int(len(disagree)),
            "high_confidence_wrong_ge90_by_model": hc_wrong,
            "low_confidence_correct_lt70_by_model": lc_ok,
            "top_confused_pairs_3models_sum": off_diag[:4],
            "top5_error_patients": pat_df.head(5).to_dict(orient="records"),
            "top5_patients_share_of_all_errors_pct": round(
                100.0 * pat_df.head(5)["total_model_errors"].sum() / max(pat_df["total_model_errors"].sum(), 1), 2
            ),
        },
        "figures_saved_count": len(figs_saved),
        "figures_saved": figs_saved,
    }
    (LOG_DIR / "stage2_eval_summary.json").write_text(
        json.dumps(summary_log, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== STAGE 2 EVALUATION COMPLETED ===")
    for r in ref_check_rows:
        print(f"  {r['model']}: Test Acc={r['recomputed_test_acc']:.4f} (ref={r['summary_test_acc']:.4f}), Test F1={r['recomputed_test_macro_f1']:.4f} (ref={r['summary_test_macro_f1']:.4f}), Val F1={r['recomputed_val_macro_f1']:.4f} (ref={r['summary_val_macro_f1']:.4f})")
    print(f"  All-3-wrong: {len(all3_wrong)} | Disagreement: {len(disagree)} | High-conf wrong (>=0.90): {hc_wrong} | Low-conf correct (<0.70): {lc_ok}")
    print(f"  Top-5 patients account for {summary_log['error_analysis_summary']['top5_patients_share_of_all_errors_pct']}% of all Test errors!")
    print(f"  Figures saved: {len(figs_saved)} files (PNG + SVG)")


if __name__ == "__main__":
    main()

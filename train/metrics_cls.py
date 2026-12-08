"""Tính toán bộ chỉ số Phân lớp (Accuracy, Macro-F1, Per-class F1, ROC-AUC, ECE) & vẽ biểu đồ."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> tuple[float, dict]:
    """Tính Expected Calibration Error (ECE) chia n_bins khoảng đều trên [0, 1]."""
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_accs, bin_confs, bin_counts = [], [], []

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences >= lo) & (confidences <= hi) if i == 0 else (confidences > lo) & (confidences <= hi)
        cnt = int(in_bin.sum())
        bin_counts.append(cnt)
        if cnt > 0:
            avg_acc = float(accuracies[in_bin].mean())
            avg_conf = float(confidences[in_bin].mean())
            ece += (cnt / len(labels)) * abs(avg_acc - avg_conf)
            bin_accs.append(avg_acc)
            bin_confs.append(avg_conf)
        else:
            bin_accs.append(0.0)
            bin_confs.append(float((lo + hi) / 2))

    high_conf_wrong = int(((predictions != labels) & (confidences > 0.90)).sum())
    return float(ece), {
        "bin_accs": bin_accs,
        "bin_confs": bin_confs,
        "bin_counts": bin_counts,
        "high_conf_errors_gt090": high_conf_wrong,
    }


def evaluate_classification(probs: np.ndarray, labels: np.ndarray, class_names: list[str]) -> dict:
    """Tính đầy đủ bộ chỉ số chuẩn Tác vụ A từ mảng xác suất softmax (N, C) và nhãn thực (N,)."""
    preds = probs.argmax(axis=1)
    num_classes = len(class_names)
    acc = float(accuracy_score(labels, preds))
    macro_p = float(precision_score(labels, preds, average="macro", zero_division=0))
    macro_r = float(recall_score(labels, preds, average="macro", zero_division=0))
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    per_cls_f1 = f1_score(labels, preds, average=None, labels=list(range(num_classes)), zero_division=0)

    try:
        auc = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")

    ece, cal_detail = compute_ece(probs, labels, n_bins=15)
    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_roc_auc": round(auc, 4),
        "ece": round(ece, 4),
        "high_conf_errors_gt090": cal_detail["high_conf_errors_gt090"],
        "per_class_f1": {name: round(float(per_cls_f1[i]), 4) for i, name in enumerate(class_names)},
        "confusion_matrix": cm.tolist(),
        "_calibration_bins": cal_detail,
    }


def plot_confusion_and_reliability(metrics: dict, class_names: list[str], out_path: Path, title: str) -> None:
    """Xuất hình 2 khung: Ma trận nhầm lẫn (Confusion Matrix) & Biểu đồ độ tin cậy (Reliability Diagram)."""
    cm = np.array(metrics["confusion_matrix"])
    cal = metrics["_calibration_bins"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    # Panel A: Confusion Matrix
    ax = axes[0]
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=20)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Nhãn dự đoán (Predicted)")
    ax.set_ylabel("Nhãn thực tế (True)")
    ax.set_title(f"Ma trận nhầm lẫn | Acc={metrics['accuracy']*100:.2f}%, Macro-F1={metrics['macro_f1']*100:.2f}%", fontsize=10)
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black", fontweight="bold")

    # Panel B: Reliability Diagram (ECE)
    ax2 = axes[1]
    n_bins = len(cal["bin_counts"])
    centers = np.linspace(0.5 / n_bins, 1.0 - 0.5 / n_bins, n_bins)
    width = 0.85 / n_bins
    accs = np.array(cal["bin_accs"])
    cnts = np.array(cal["bin_counts"])
    mask = cnts > 0
    ax2.plot([0, 1], [0, 1], "--", color="#718096", label="Hiệu chuẩn hoàn hảo")
    ax2.bar(centers[mask], accs[mask], width=width, color="#3182ce", alpha=0.8, edgecolor="#1a365d", label="Accuracy thực tế theo bin")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1.05)
    ax2.set_xlabel("Độ tự tin dự đoán (Confidence)")
    ax2.set_ylabel("Độ chính xác thực tế (Accuracy)")
    ax2.set_title(
        f"Biểu đồ hiệu chuẩn | ECE={metrics['ece']:.4f} | Lỗi tự tin >0.90: {metrics['high_conf_errors_gt090']} ca",
        fontsize=10,
    )
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(title, fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close(fig)

"""Sinh bộ biểu đồ thống kê dữ liệu & kiểm toán rò rỉ 3 lớp phục vụ Mốc M1 và Chương 2."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

AUDIT = Path("outputs/audit")


def plot_fig1_datasets_and_splits(df: pd.DataFrame, audit: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel A: Quy mô 3 bộ dữ liệu theo lớp
    ax = axes[0]
    sources = ["figshare", "brisc2025", "lgg_flair"]
    src_labels = ["Nhánh 1: Figshare\n(T1-CE, 233 PID)", "Nhánh 2: BRISC 2025\n(T1-w, 4 lớp)", "Nhánh 3: LGG-FLAIR\n(FLAIR OOD, 110 PID)"]
    classes = ["glioma", "meningioma", "pituitary", "no_tumor"]
    colors = {"glioma": "#2b6cb0", "meningioma": "#dd6b20", "pituitary": "#805ad5", "no_tumor": "#718096"}

    # Với LGG-FLAIR tách lát có u vs lát rỗng để trực quan
    bottom = np.zeros(3)
    for cls in classes:
        vals = []
        for s in sources:
            sub = df[df["source_dataset"] == s]
            if s == "lgg_flair":
                if cls == "glioma":
                    vals.append(int((~sub["is_empty_mask"]).sum()))
                elif cls == "no_tumor":
                    vals.append(int(sub["is_empty_mask"].sum()))
                else:
                    vals.append(0)
            else:
                vals.append(int((sub["class_label"] == cls).sum()))
        vals_arr = np.array(vals, dtype=float)
        lbl = "no_tumor / lát rỗng FLAIR" if cls == "no_tumor" else cls
        bars = ax.bar(src_labels, vals_arr, bottom=bottom, label=lbl, color=colors[cls], width=0.52)
        for i, v in enumerate(vals):
            if v >= 350:
                ax.text(i, bottom[i] + v / 2, f"{v:,}", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottom += vals_arr

    for i, tot in enumerate(bottom):
        ax.text(i, tot + 90, f"Tổng: {int(tot):,}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, max(bottom) * 1.15)
    ax.set_ylabel("Số lượng lát cắt MRI 2D")
    ax.set_title("(A) Quy mô & Phân bố lớp của 3 nhánh dữ liệu", fontweight="bold")
    ax.legend(loc="upper right", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Phân bố Train / Val / Test trên chuẩn lõi Figshare (theo ảnh & PID)
    ax2 = axes[1]
    f = df[df["source_dataset"] == "figshare"]
    splits = ["train", "val", "test"]
    x = np.arange(len(splits))
    w = 0.24
    for idx, cls in enumerate(["glioma", "meningioma", "pituitary"]):
        cnts = [int(((f["split"] == sp) & (f["class_label"] == cls)).sum()) for sp in splits]
        rects = ax2.bar(x + (idx - 1) * w, cnts, width=w, label=cls, color=colors[cls])
        for rect in rects:
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2, h + 15, str(int(h)), ha="center", va="bottom", fontsize=8.5)

    pid_cnts = [f.loc[f["split"] == sp, "patient_or_cluster_id"].nunique() for sp in splits]
    img_cnts = [int((f["split"] == sp).sum()) for sp in splits]
    ax2.set_xticks(x)
    ax2.set_xticklabels([
        f"{sp.upper()}\n({img_cnts[i]:,} ảnh | {pid_cnts[i]} PID)" for i, sp in enumerate(splits)
    ])
    ax2.set_ylim(0, max(img_cnts) * 0.62)
    ax2.set_ylabel("Số lượng lát cắt")
    ax2.set_title("(B) Chia tách 70/15/15 theo PID trên Figshare (0% rò rỉ)", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out = AUDIT / "fig1_dataset_and_splits.png"
    plt.savefig(out, dpi=200)
    plt.close(fig)
    return out


def plot_fig2_leakage_audit(audit: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel A: Đường cong hiệu chuẩn ngưỡng Cosine Lớp 3 trên Figshare PID thật
    ax = axes[0]
    sweep = audit.get("layer3", {}).get("calibration_sweep", [])
    if sweep:
        thrs = [r["cosine_thr"] for r in sweep]
        # Chỉ vẽ điểm Precision khi có ít nhất 5 cặp trên Figshare (tránh 0/0 = 0% gây hiểu nhầm)
        valid_t = [r["cosine_thr"] for r in sweep if r["figshare_pairs"] >= 5]
        valid_p = [r["figshare_pair_precision"] * 100 for r in sweep if r["figshare_pairs"] >= 5]
        max_cls = [r["brisc_max_non_fig_cluster_size"] for r in sweep]
        chosen = audit["layer3"]["chosen_cosine_threshold"]

        ax.plot(valid_t, valid_p, marker="o", color="#2b6cb0", linewidth=2.2, label="Precision cùng PID trên Figshare (%)")
        ax.axvline(chosen, color="#c53030", linestyle="--", linewidth=1.8, label=f"Ngưỡng tối ưu t* = {chosen} (93.5%)")
        ax.axhline(93.0, color="#718096", linestyle=":", linewidth=1.2, label="Ngưỡng kiểm chuẩn >= 93%")
        ax.set_xlabel("Ngưỡng Cosine Similarity (DINOv2 ViT-S/14)")
        ax.set_ylabel("Precision ghép đúng cùng bệnh nhân (%)", color="#2b6cb0")
        ax.set_xlim(min(thrs) - 0.003, max(thrs) + 0.003)
        ax.set_ylim(20, 102)
        ax.grid(True, linestyle="--", alpha=0.35)

        ax_r = ax.twinx()
        ax_r.plot(thrs, max_cls, marker="s", color="#dd6b20", linestyle="-.", linewidth=1.8, label="Cỡ cụm giả-PID lớn nhất (BRISC)")
        ax_r.set_ylabel("Kích thước cụm lớn nhất trên BRISC (số lát)", color="#dd6b20")
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax_r.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="lower left", fontsize=8)
    ax.set_title("(A) Hiệu chuẩn ngưỡng Lớp 3 trên 233 PID thật Figshare", fontweight="bold")

    # Panel B: Đối chiếu phân bổ 6.000 ảnh BRISC giữa split gốc vs. split sạch & split_2b
    ax2 = axes[1]
    sp_clean = audit["split"]["brisc2025"]
    sp_2b = audit["split_2b_brisc"]
    cats = ["Train", "Val", "Test", "Excluded\nLeak", "Excluded\nDup"]
    orig_vals = [5000, 0, 1000, 0, 0]
    clean_vals = [
        sp_clean.get("train", 0), sp_clean.get("val", 0), sp_clean.get("test", 0),
        sp_clean.get("excluded_leak", 0), sp_clean.get("excluded_dup", 0),
    ]
    recl_vals = [
        sp_2b.get("train", 0), sp_2b.get("val", 0), sp_2b.get("test", 0),
        0, sp_2b.get("excluded_dup", 0),
    ]
    x = np.arange(len(cats))
    w = 0.26
    b1 = ax2.bar(x - w, orig_vals, width=w, label="Split công bố gốc (Rò rỉ nặng)", color="#a0aec0")
    b2 = ax2.bar(x, clean_vals, width=w, label="Split sạch (Giữ Test gốc, lọc Leak)", color="#2b6cb0")
    b3 = ax2.bar(x + w, recl_vals, width=w, label="Split 2b (Tái chia 70/15/15 theo cụm)", color="#38a169")
    for bars in (b1, b2, b3):
        for r in bars:
            h = int(r.get_height())
            if h > 0:
                ax2.text(r.get_x() + r.get_width() / 2, h + 45, str(h), ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0, 5600)
    ax2.set_ylabel("Số lượng ảnh BRISC 2025")
    ax2.set_title("(B) Xử lý rò rỉ trên BRISC 2025 sau đủ 3 lớp kiểm toán", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.2)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out = AUDIT / "fig2_leakage_audit_brisc.png"
    plt.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> None:
    df = pd.read_csv("data/processed/master_manifest.csv", keep_default_na=False)
    audit = json.loads((AUDIT / "leakage_audit.json").read_text(encoding="utf-8"))
    f1 = plot_fig1_datasets_and_splits(df, audit)
    f2 = plot_fig2_leakage_audit(audit)
    print(f"Đã xuất biểu đồ:\n - {f1}\n - {f2}")


if __name__ == "__main__":
    main()

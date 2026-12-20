"""Kiểm toán toàn diện bộ dữ liệu sau tiền xử lý (Giai đoạn 01 — Dataset Audit).

Không thay đổi dữ liệu gốc, master_manifest.csv hay bất kỳ split nào.
Xuất toàn bộ bảng số liệu, báo cáo Markdown và 6 biểu đồ trực quan vào:
    outputs/thesis_experiments/01_dataset_audit/
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "thesis_experiments" / "01_dataset_audit"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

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


def imread_gray(path: Path) -> np.ndarray | None:
    """Đọc ảnh xám an toàn với đường dẫn có dấu tiếng Việt trên Windows."""
    if not path.is_file():
        return None
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def count_raw_files(cfg: dict) -> dict[str, dict[str, int]]:
    """Đếm trực tiếp tệp gốc trong data/raw/ cho 3 nguồn dữ liệu."""
    fig_dir = ROOT / cfg["paths"]["figshare"]
    brisc_dir = ROOT / cfg["paths"]["brisc2025"]
    lgg_dir = ROOT / cfg["paths"]["lgg_flair"]

    fig_mats = list(fig_dir.rglob("*.mat")) if fig_dir.exists() else []

    brisc_cls_dir = brisc_dir / "classification_task"
    brisc_seg_dir = brisc_dir / "segmentation_task"
    brisc_cls_imgs = (
        [p for p in brisc_cls_dir.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        if brisc_cls_dir.exists()
        else []
    )
    brisc_seg_imgs = (
        [p for p in (brisc_seg_dir).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png") and "images" in [x.lower() for x in p.parts]]
        if brisc_seg_dir.exists()
        else []
    )
    brisc_seg_masks = (
        [p for p in (brisc_seg_dir).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png") and "masks" in [x.lower() for x in p.parts]]
        if brisc_seg_dir.exists()
        else []
    )

    lgg_tifs = list(lgg_dir.rglob("*.tif")) if lgg_dir.exists() else []
    lgg_masks = [p for p in lgg_tifs if p.stem.endswith("_mask")]
    lgg_imgs = [p for p in lgg_tifs if not p.stem.endswith("_mask")]
    lgg_patient_dirs = [p for p in lgg_dir.rglob("*") if p.is_dir() and p.name.startswith("TCGA_")] if lgg_dir.exists() else []

    return {
        "figshare": {
            "raw_mat_files": len(fig_mats),
        },
        "brisc2025": {
            "raw_cls_images": len(brisc_cls_imgs),
            "raw_seg_images": len(brisc_seg_imgs),
            "raw_seg_masks": len(brisc_seg_masks),
        },
        "lgg_flair": {
            "raw_tif_images": len(lgg_imgs),
            "raw_tif_masks": len(lgg_masks),
            "raw_patient_folders": len(lgg_patient_dirs),
        },
    }


def check_paths_and_masks(df: pd.DataFrame) -> dict:
    """Kiểm tra tồn tại thực tế toàn bộ đường dẫn ảnh/mask và xác minh khả năng đọc + kích thước."""
    img_missing = 0
    img_unreadable = 0
    mask_missing = 0
    mask_unreadable = 0
    shape_mismatch = 0
    empty_mask_mismatch = 0

    by_source: dict[str, dict[str, int]] = {}
    for src in sorted(df["source_dataset"].unique()):
        by_source[src] = {
            "total": 0,
            "img_exists": 0,
            "img_missing": 0,
            "has_mask_true": 0,
            "mask_valid_non_empty": 0,
            "mask_empty": 0,
            "mask_missing_or_none": 0,
            "mask_file_missing_on_disk": 0,
        }

    # Check existence for 100% of rows; decode verification on stratified sample (300 images) + all missing checks
    sample_idx = set(
        df.groupby("source_dataset", group_keys=False)
        .apply(lambda g: g.sample(min(100, len(g)), random_state=42), include_groups=False)
        .index.tolist()
    )

    checked_decode = 0
    for idx, r in df.iterrows():
        src = r["source_dataset"]
        st = by_source[src]
        st["total"] += 1

        ip = ROOT / str(r["image_path"])
        if ip.is_file():
            st["img_exists"] += 1
        else:
            st["img_missing"] += 1
            img_missing += 1

        has_mask = str(r["has_mask"]).lower() == "true"
        is_empty = str(r["is_empty_mask"]).lower() == "true"
        mp_str = str(r["mask_path"]).strip()

        if has_mask:
            st["has_mask_true"] += 1
            if is_empty:
                st["mask_empty"] += 1
            else:
                st["mask_valid_non_empty"] += 1
            mp = ROOT / mp_str if mp_str else None
            if mp is None or not mp.is_file():
                st["mask_file_missing_on_disk"] += 1
                mask_missing += 1
        else:
            st["mask_missing_or_none"] += 1

        if idx in sample_idx and ip.is_file():
            checked_decode += 1
            im = imread_gray(ip)
            if im is None or im.size == 0:
                img_unreadable += 1
            elif has_mask and mp_str:
                mp = ROOT / mp_str
                if mp.is_file():
                    mk = imread_gray(mp)
                    if mk is None or mk.size == 0:
                        mask_unreadable += 1
                    else:
                        if mk.shape != im.shape:
                            shape_mismatch += 1
                        actual_empty = bool((mk > 127).sum() == 0)
                        if actual_empty != is_empty:
                            empty_mask_mismatch += 1

    return {
        "total_rows_checked": int(len(df)),
        "img_missing_on_disk": img_missing,
        "mask_missing_on_disk": mask_missing,
        "decode_sample_size": checked_decode,
        "decode_img_unreadable": img_unreadable,
        "decode_mask_unreadable": mask_unreadable,
        "decode_shape_mismatch": shape_mismatch,
        "decode_empty_flag_mismatch": empty_mask_mismatch,
        "by_source": by_source,
    }


def check_patient_overlaps(df: pd.DataFrame) -> dict:
    """Kiểm tra giao thoa patient_or_cluster_id giữa các tập train / val / test."""
    results = {}

    # 1. Figshare split
    fig = df[df["source_dataset"] == "figshare"]
    f_tr = set(fig[fig["split"] == "train"]["patient_or_cluster_id"])
    f_va = set(fig[fig["split"] == "val"]["patient_or_cluster_id"])
    f_te = set(fig[fig["split"] == "test"]["patient_or_cluster_id"])
    results["figshare_split"] = {
        "train_pids": len(f_tr),
        "val_pids": len(f_va),
        "test_pids": len(f_te),
        "train_inter_val": len(f_tr & f_va),
        "train_inter_test": len(f_tr & f_te),
        "val_inter_test": len(f_va & f_te),
    }

    # 2. BRISC split (clean official test)
    br = df[df["source_dataset"] == "brisc2025"]
    b_tr = set(br[br["split"] == "train"]["patient_or_cluster_id"])
    b_va = set(br[br["split"] == "val"]["patient_or_cluster_id"])
    b_te = set(br[br["split"] == "test"]["patient_or_cluster_id"])
    results["brisc_split_clean_official"] = {
        "train_clusters": len(b_tr),
        "val_clusters": len(b_va),
        "test_clusters": len(b_te),
        "train_inter_val": len(b_tr & b_va),
        "train_inter_test": len(b_tr & b_te),
        "val_inter_test": len(b_va & b_te),
    }

    # 3. BRISC split_2b (reclustered 70/15/15)
    b2_tr = set(br[br["split_2b"] == "train"]["patient_or_cluster_id"])
    b2_va = set(br[br["split_2b"] == "val"]["patient_or_cluster_id"])
    b2_te = set(br[br["split_2b"] == "test"]["patient_or_cluster_id"])
    results["brisc_split_2b_reclustered"] = {
        "train_clusters": len(b2_tr),
        "val_clusters": len(b2_va),
        "test_clusters": len(b2_te),
        "train_inter_val": len(b2_tr & b2_va),
        "train_inter_test": len(b2_tr & b2_te),
        "val_inter_test": len(b2_va & b2_te),
    }

    # 4. Cross-source Figshare vs BRISC
    fig_pids = set(fig["patient_or_cluster_id"])
    br_non_dup = br[br["split"] != "excluded_dup"]
    br_pids_all = set(br["patient_or_cluster_id"])
    br_pids_non_dup = set(br_non_dup["patient_or_cluster_id"])
    shared_fig_brisc_pids = fig_pids & br_pids_non_dup

    br_linked_to_fig_l2 = int((br_non_dup["ncc_fig_best"].astype(float) >= 0.98).sum())
    br_linked_to_fig_total = int(br_non_dup["patient_or_cluster_id"].isin(fig_pids).sum())
    br_linked_by_class = (
        br_non_dup[br_non_dup["patient_or_cluster_id"].isin(fig_pids)]["class_label"]
        .value_counts()
        .to_dict()
    )

    # Check if BRISC official split (orig_split) leaked Figshare PIDs across train/test
    br_orig_tr_pids = set(br_non_dup[br_non_dup["orig_split"] == "train"]["patient_or_cluster_id"])
    br_orig_te_pids = set(br_non_dup[br_non_dup["orig_split"] == "test"]["patient_or_cluster_id"])

    results["figshare_vs_brisc_overlap"] = {
        "figshare_total_pids": len(fig_pids),
        "brisc_total_clusters_non_dup": len(br_pids_non_dup),
        "shared_figshare_pids_in_brisc": len(shared_fig_brisc_pids),
        "brisc_non_dup_images_linked_to_figshare_l2_ncc": br_linked_to_fig_l2,
        "brisc_non_dup_images_linked_to_figshare_total_after_l3": br_linked_to_fig_total,
        "brisc_non_dup_images_linked_to_figshare_pct": round(100.0 * br_linked_to_fig_total / len(br_non_dup), 2),
        "brisc_linked_by_class": br_linked_by_class,
        "brisc_official_split_leaked_clusters": len(br_orig_tr_pids & br_orig_te_pids),
        "brisc_all_rows_shared_pids_with_figshare": len(fig_pids & br_pids_all),
    }

    # 5. LGG-FLAIR vs T1-CE sources
    lgg_pids = set(df[df["source_dataset"] == "lgg_flair"]["patient_or_cluster_id"])
    results["lgg_vs_t1ce_overlap"] = {
        "lgg_pids": len(lgg_pids),
        "lgg_inter_figshare": len(lgg_pids & fig_pids),
        "lgg_inter_brisc": len(lgg_pids & br_pids_all),
    }

    return results


def audit_training_runs() -> list[dict]:
    """Đọc toàn bộ summary.json trong outputs/cls/ để xác định chính xác dữ liệu đã dùng."""
    cls_dir = ROOT / "outputs" / "cls"
    runs = []
    if not cls_dir.exists():
        return runs
    for summ_path in sorted(cls_dir.glob("*/summary.json")):
        data = json.loads(summ_path.read_text(encoding="utf-8"))
        si = data.get("split_info", {})
        runs.append({
            "run_dir": summ_path.parent.name,
            "model": data.get("model_name"),
            "source_dataset": data.get("source_dataset"),
            "split_mode": si.get("split_mode"),
            "train_samples": si.get("train_samples"),
            "val_samples": si.get("val_samples"),
            "test_samples": si.get("test_samples"),
            "epochs_ran": data.get("epochs_ran"),
            "best_epoch": data.get("best_epoch"),
            "test_acc": (data.get("test_metrics") or {}).get("accuracy"),
            "test_macro_f1": (data.get("test_metrics") or {}).get("macro_f1"),
        })
    return runs


# ======================== PLOTTING FUNCTIONS ========================


def plot_fig01_class_distribution(df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), dpi=200)
    colors = {
        "glioma": "#1D4ED8",
        "meningioma": "#0F766E",
        "pituitary": "#7C3AED",
        "no_tumor": "#475569",
    }
    labels_vi = {
        "glioma": "Glioma",
        "meningioma": "Meningioma",
        "pituitary": "Pituitary",
        "no_tumor": "No Tumor",
    }

    panels = [
        ("Figshare (T1-CE · Chuẩn vàng PID)\n3.064 ảnh (0 trùng)", df[df["source_dataset"] == "figshare"], ["glioma", "meningioma", "pituitary"], False),
        ("BRISC 2025 (T1-CE · Sau lọc trùng Lớp 1)\n5.856 ảnh (đã loại 144 trùng)", df[(df["source_dataset"] == "brisc2025") & (df["split"] != "excluded_dup")], ["glioma", "meningioma", "pituitary", "no_tumor"], False),
        ("LGG-FLAIR (TCIA · OOD Test)\n3.929 lát cắt (110 bệnh nhân · nhãn glioma)", df[df["source_dataset"] == "lgg_flair"], ["Có u\n(mask ≠ ∅)", "Không u\n(mask = ∅)"], True),
    ]

    for ax, (title, sub, cls_order, is_lgg) in zip(axes, panels):
        if is_lgg:
            non_empty = int((sub["is_empty_mask"].astype(str).str.lower() == "false").sum())
            empty = int((sub["is_empty_mask"].astype(str).str.lower() == "true").sum())
            counts = [non_empty, empty]
            bar_cols = ["#1D4ED8", "#64748B"]
            tick_labels = cls_order
        else:
            counts = [int((sub["class_label"] == c).sum()) for c in cls_order]
            bar_cols = [colors[c] for c in cls_order]
            tick_labels = [labels_vi[c] for c in cls_order]
        total = max(sum(counts), 1)
        x = np.arange(len(cls_order))
        bars = ax.bar(x, counts, color=bar_cols, width=0.55, edgecolor="#1E293B", linewidth=0.5)
        ax.set_title(title, fontsize=10.2, fontweight="bold", pad=10, color="#0F172A")
        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels, fontsize=9.2)
        ax.set_ylabel("Số lượng lát cắt MRI", fontsize=9.5)
        ax.set_ylim(0, max(counts) * 1.22)
        for b, cnt in zip(bars, counts):
            ax.text(
                b.get_x() + b.get_width() / 2,
                cnt + max(counts) * 0.025,
                f"{cnt:,}\n({100.0 * cnt / total:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="semibold",
                color="#0F172A",
            )

    fig.suptitle("Phân bố các lớp bệnh lý theo từng nguồn dữ liệu (master_manifest.csv)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "fig01_class_distribution.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    return out


def plot_fig02_split_distribution(df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=200)
    split_colors = {"train": "#1D4ED8", "val": "#0D9488", "test": "#D97706"}

    configs = [
        ("Figshare — Split chính (70/15/15 theo PID)\n2.151 / 458 / 455", df[df["source_dataset"] == "figshare"], "split", ["glioma", "meningioma", "pituitary"]),
        ("BRISC 2025 — Split 2a (Giữ Test gốc, lọc rò rỉ)\n1.587 / 304 / 992", df[(df["source_dataset"] == "brisc2025") & (df["split"].isin(["train", "val", "test"]))], "split", ["glioma", "meningioma", "pituitary", "no_tumor"]),
        ("BRISC 2025 — Split 2b (Tái chia 70/15/15 theo cụm)\n4.138 / 838 / 880", df[(df["source_dataset"] == "brisc2025") & (df["split_2b"].isin(["train", "val", "test"]))], "split_2b", ["glioma", "meningioma", "pituitary", "no_tumor"]),
    ]

    for ax, (title, sub, col, cls_order) in zip(axes, configs):
        x = np.arange(len(cls_order))
        w = 0.25
        for i, sp in enumerate(["train", "val", "test"]):
            vals = [int(((sub["class_label"] == c) & (sub[col] == sp)).sum()) for c in cls_order]
            bars = ax.bar(x + (i - 1) * w, vals, width=w, label=sp.capitalize(), color=split_colors[sp])
            for b, v in zip(bars, vals):
                if v > 0:
                    ax.text(b.get_x() + b.get_width() / 2, v + 18, str(v), ha="center", va="bottom", fontsize=7.5, color="#1E293B")
        ax.set_title(title, fontsize=10, fontweight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("_", " ").title() for c in cls_order], fontsize=9)
        ax.set_ylabel("Số ảnh", fontsize=9.5)
        ax.legend(frameon=True, fontsize=8.5, loc="upper right")
        ymax = max(100, int(sub.groupby(["class_label", col]).size().max()))
        ax.set_ylim(0, ymax * 1.2)

    fig.suptitle("Phân bố Train / Validation / Test theo từng lớp (0% rò rỉ bệnh nhân / cụm)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "fig02_split_distribution.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    return out


def plot_fig03_dedup_before_after(df: pd.DataFrame, audit_json: dict) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=200)

    # Panel 1: Before vs After Dedup across 3 sources
    sources = ["Figshare", "BRISC 2025\n(Split 2b)", "BRISC 2025\n(Split 2a sạch)", "LGG-FLAIR\n(OOD)"]
    raw_counts = [3064, 6000, 6000, 3929]
    usable_counts = [
        int((df["source_dataset"] == "figshare").sum()),
        int(((df["source_dataset"] == "brisc2025") & (df["split_2b"].isin(["train", "val", "test"]))).sum()),
        int(((df["source_dataset"] == "brisc2025") & (df["split"].isin(["train", "val", "test"]))).sum()),
        int((df["source_dataset"] == "lgg_flair").sum()),
    ]
    x = np.arange(len(sources))
    w = 0.34
    b1 = ax1.bar(x - w / 2, raw_counts, width=w, label="Ban đầu (data/raw)", color="#94A3B8")
    b2 = ax1.bar(x + w / 2, usable_counts, width=w, label="Sử dụng được sau kiểm toán", color="#1D4ED8")
    for bars in (b1, b2):
        for b in bars:
            v = int(b.get_height())
            ax1.text(b.get_x() + b.get_width() / 2, v + 90, f"{v:,}", ha="center", va="bottom", fontsize=8.5, fontweight="semibold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(sources, fontsize=9)
    ax1.set_ylabel("Số lượng lát cắt MRI", fontsize=9.5)
    ax1.set_title("So sánh quy mô Trước và Sau lọc trùng / loại rò rỉ", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 7800)
    ax1.legend(fontsize=8.5, loc="upper right")

    # Panel 2: Breakdown of BRISC 6.000 images (Split 2a)
    br = df[df["source_dataset"] == "brisc2025"]
    cats = [
        "Giữ lại Train (sạch)",
        "Giữ lại Val (sạch)",
        "Giữ lại Test (gốc)",
        "Loại: Trùng pixel\n(Lớp 1 SHA-256)",
        "Loại: Rò rỉ Train↔Test\n(Lớp 2 NCC + Lớp 3 DINOv2)",
    ]
    vals = [
        int((br["split"] == "train").sum()),
        int((br["split"] == "val").sum()),
        int((br["split"] == "test").sum()),
        int((br["split"] == "excluded_dup").sum()),
        int((br["split"] == "excluded_leak").sum()),
    ]
    bar_cols = ["#1D4ED8", "#0D9488", "#0369A1", "#DC2626", "#D97706"]
    y = np.arange(len(cats))
    bars = ax2.barh(y, vals, color=bar_cols, height=0.58)
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Số ảnh trong BRISC 2025 (Tổng = 6.000)", fontsize=9.5)
    ax2.set_title("Phân rã nguyên nhân giữ/loại trên BRISC 2025 (Split 2a)", fontsize=10.5, fontweight="bold")
    ax2.set_xlim(0, max(vals) * 1.25)
    for b, v in zip(bars, vals):
        ax2.text(v + 45, b.get_y() + b.get_height() / 2, f"{v:,} ({100.0 * v / 6000:.1f}%)", va="center", fontsize=8.5, fontweight="semibold")

    fig.suptitle("Hiệu quả đường ống chống rò rỉ 3 lớp (SHA-256 → NCC 8 hướng → DINOv2 Cosine)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "fig03_dedup_before_after.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    return out


def plot_fig04_representative_classes(df: pd.DataFrame) -> Path:
    """5 ảnh đại diện: Figshare Glioma, Meningioma, Pituitary; BRISC No Tumor; LGG-FLAIR Glioma."""
    selections = [
        ("Figshare · Glioma\n(T1-CE)", df[(df["source_dataset"] == "figshare") & (df["class_label"] == "glioma") & (df["split"] == "train")].iloc[0]),
        ("Figshare · Meningioma\n(T1-CE)", df[(df["source_dataset"] == "figshare") & (df["class_label"] == "meningioma") & (df["split"] == "train")].iloc[0]),
        ("Figshare · Pituitary\n(T1-CE)", df[(df["source_dataset"] == "figshare") & (df["class_label"] == "pituitary") & (df["split"] == "train")].iloc[0]),
        ("BRISC 2025 · No Tumor\n(T1-CE)", df[(df["source_dataset"] == "brisc2025") & (df["class_label"] == "no_tumor") & (df["split_2b"] == "train")].iloc[0]),
        ("LGG-FLAIR · Glioma\n(FLAIR · OOD)", df[(df["source_dataset"] == "lgg_flair") & (df["class_label"] == "glioma")].iloc[5]),
    ]

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.6), dpi=200)
    for ax, (title, r) in zip(axes, selections):
        im = imread_gray(ROOT / r["image_path"])
        ax.imshow(im, cmap="gray")
        ax.set_title(title, fontsize=9.5, fontweight="bold", pad=6)
        ax.set_xlabel(f"ID: {r['image_id']}\nPID: {r['patient_or_cluster_id']}", fontsize=7.8, color="#475569")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#CBD5E1")

    fig.suptitle("Ảnh MRI đại diện từng lớp bệnh lý và nguồn dữ liệu sau chuẩn hóa PNG 8-bit", fontsize=12, fontweight="bold", y=1.03)
    fig.tight_layout()
    out = FIG_DIR / "fig04_representative_classes.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    return out


def plot_fig05_mri_mask_overlay(df: pd.DataFrame) -> Path:
    """5 hàng × 3 cột (Ảnh MRI gốc | Mặt nạ khối u | Chồng mặt nạ & đường viền)."""
    has_non_empty = df[(df["has_mask"].astype(str).str.lower() == "true") & (df["is_empty_mask"].astype(str).str.lower() == "false")]

    rows = [
        ("Figshare · Glioma", has_non_empty[(has_non_empty["source_dataset"] == "figshare") & (has_non_empty["class_label"] == "glioma") & (has_non_empty["split"] == "train")].iloc[0]),
        ("Figshare · Meningioma", has_non_empty[(has_non_empty["source_dataset"] == "figshare") & (has_non_empty["class_label"] == "meningioma") & (has_non_empty["split"] == "train")].iloc[0]),
        ("Figshare · Pituitary", has_non_empty[(has_non_empty["source_dataset"] == "figshare") & (has_non_empty["class_label"] == "pituitary") & (has_non_empty["split"] == "train")].iloc[0]),
        ("BRISC 2025 · Glioma", has_non_empty[(has_non_empty["source_dataset"] == "brisc2025") & (has_non_empty["class_label"] == "glioma") & (has_non_empty["split_2b"] == "train")].iloc[0]),
        ("LGG-FLAIR · Glioma (OOD)", has_non_empty[has_non_empty["source_dataset"] == "lgg_flair"].iloc[10]),
    ]

    fig, axes = plt.subplots(len(rows), 3, figsize=(9.6, 14.5), dpi=200)
    col_titles = ["Ảnh MRI gốc (PNG 8-bit)", "Mặt nạ khối u (Ground Truth)", "Ảnh chồng mặt nạ & đường viền"]

    for r_idx, (label, row) in enumerate(rows):
        im = imread_gray(ROOT / row["image_path"])
        mk = imread_gray(ROOT / row["mask_path"])
        mk_bin = (mk > 127).astype(np.uint8)
        area_pct = 100.0 * mk_bin.mean()

        overlay = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
        # Blue-cyan translucent overlay + bright yellow contour
        tint = overlay.copy()
        tint[mk_bin == 1] = [37, 99, 235]
        overlay = cv2.addWeighted(overlay, 0.62, tint, 0.38, 0)
        contours, _ = cv2.findContours(mk_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (250, 204, 21), 2)

        imgs = [im, mk_bin * 255, overlay]
        cmaps = ["gray", "gray", None]

        for c_idx in range(3):
            ax = axes[r_idx, c_idx]
            ax.imshow(imgs[c_idx], cmap=cmaps[c_idx])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10, fontweight="bold", pad=8)
            if c_idx == 0:
                ax.set_ylabel(f"{label}\n({row['image_id']})", fontsize=8.8, fontweight="bold", color="#0F172A")
            if c_idx == 2:
                ax.set_xlabel(f"Diện tích vùng u: {area_pct:.2f}% ({im.shape[1]}×{im.shape[0]})", fontsize=8, color="#334155")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Minh họa cặp Ảnh MRI – Mặt nạ – Chồng mặt nạ trên các nguồn dữ liệu có mask", fontsize=12, fontweight="bold", y=1.005)
    fig.tight_layout()
    out = FIG_DIR / "fig05_mri_mask_overlay.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    return out


def plot_fig06_duplicate_near_duplicate(df: pd.DataFrame) -> Path:
    """3 hàng × 2 cột minh họa thực tế:
    1. Lớp 1 (SHA-256 trùng pixel 100% nội bộ BRISC)
    2. Lớp 2 (NCC >= 0.98 xuyên nguồn BRISC <-> Figshare)
    3. Lớp 3 (DINOv2 Cosine >= 0.965, NCC < 0.98 — cùng cụm giả-PID xuyên nguồn BRISC <-> Figshare)
    """
    id_to_row = {r["image_id"]: r for _, r in df.iterrows()}

    # 1. Layer 1 exact pixel dup in BRISC
    l1_candidates = df[(df["source_dataset"] == "brisc2025") & (df["dup_of"].astype(str).str.strip() != "")]
    r1_b = l1_candidates.iloc[0]
    r1_a = id_to_row[str(r1_b["dup_of"])]

    # 2. Layer 2 NCC >= 0.98 BRISC <-> Figshare
    br = df[(df["source_dataset"] == "brisc2025") & (df["split"] != "excluded_dup")]
    l2_candidates = br[br["ncc_fig_best"].astype(float) >= 0.995]
    r2_b = l2_candidates.iloc[0]
    fig_same_pid = df[(df["source_dataset"] == "figshare") & (df["patient_or_cluster_id"] == r2_b["ncc_fig_pid"])]
    # Pick the Figshare slice of that PID with closest shape/appearance (first match of same class)
    r2_a = fig_same_pid[fig_same_pid["class_label"] == r2_b["class_label"]].iloc[0] if len(fig_same_pid) else df[df["source_dataset"] == "figshare"].iloc[0]

    # 3. Layer 3 DINOv2 linked BRISC <-> Figshare where NCC < 0.98
    fig_pids = set(df[df["source_dataset"] == "figshare"]["patient_or_cluster_id"])
    l3_candidates = br[(br["ncc_fig_best"].astype(float) < 0.98) & (br["patient_or_cluster_id"].isin(fig_pids))]
    r3_b = l3_candidates.iloc[0]
    fig_l3 = df[(df["source_dataset"] == "figshare") & (df["patient_or_cluster_id"] == r3_b["patient_or_cluster_id"])]
    r3_a = fig_l3.iloc[0]

    pairs = [
        (
            "Lớp 1 · Trùng pixel 100% (SHA-256 nội bộ BRISC)",
            r1_a,
            r1_b,
            f"Cùng h_pix = {str(r1_a['h_pix'])[:12]}…",
        ),
        (
            "Lớp 2 · Gần trùng xuyên nguồn BRISC ↔ Figshare (NCC ≥ 0,98)",
            r2_a,
            r2_b,
            f"NCC = {float(r2_b['ncc_fig_best']):.4f} · Cùng PID {r2_a['patient_or_cluster_id']}",
        ),
        (
            "Lớp 3 · Lát cắt lân cận cùng bệnh nhân (DINOv2 Cosine ≥ 0,965)",
            r3_a,
            r3_b,
            f"NCC = {float(r3_b['ncc_fig_best']):.3f} (< 0,98) · Nối về PID {r3_a['patient_or_cluster_id']}",
        ),
    ]

    fig, axes = plt.subplots(3, 2, figsize=(9.2, 11.2), dpi=200)
    for row_i, (row_title, ra, rb, note) in enumerate(pairs):
        for col_i, r in enumerate((ra, rb)):
            ax = axes[row_i, col_i]
            im = imread_gray(ROOT / r["image_path"])
            ax.imshow(im, cmap="gray")
            tag = "Ảnh gốc / Tham chiếu" if col_i == 0 else "Ảnh trùng / Liên kết phát hiện"
            ax.set_title(f"{tag}\n{r['source_dataset']} | {r['image_id']}", fontsize=8.8, fontweight="bold")
            ax.set_xlabel(f"Lớp: {r['class_label']} | PID/Cụm: {r['patient_or_cluster_id']} | split={r['split']}", fontsize=7.8, color="#334155")
            ax.set_xticks([])
            ax.set_yticks([])
        # Centered row banner
        axes[row_i, 0].text(
            1.08,
            1.22,
            f"{row_title}  —  {note}",
            transform=axes[row_i, 0].transAxes,
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#1E3A8A",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#EFF6FF", edgecolor="#BFDBFE"),
        )

    fig.suptitle("Ví dụ thực tế ảnh trùng và gần trùng phát hiện qua 3 lớp lọc rò rỉ", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout(h_pad=2.8)
    out = FIG_DIR / "fig06_duplicate_near_duplicate_examples.png"
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    manifest_path = ROOT / cfg["paths"]["manifest"]
    manifest_sha = sha256_file(manifest_path)

    df = pd.read_csv(manifest_path, keep_default_na=False)
    audit_json = json.loads((ROOT / "outputs" / "audit" / "leakage_audit.json").read_text(encoding="utf-8"))

    # 1. Raw file counts
    raw_counts = count_raw_files(cfg)

    # 2 & 3. Dedup & exclusions summary per source
    source_summary = []
    for src in ["figshare", "brisc2025", "lgg_flair"]:
        sub = df[df["source_dataset"] == src]
        excl_dup = int((sub["split"] == "excluded_dup").sum())
        excl_leak = int((sub["split"] == "excluded_leak").sum())
        after_l1_dedup = int(len(sub) - excl_dup)
        usable_split = int(sub["split"].isin(["train", "val", "test", "ood_test"]).sum())
        usable_split_2b = int(sub["split_2b"].isin(["train", "val", "test"]).sum()) if src == "brisc2025" else usable_split
        n_orig_pid = int(sub[sub["orig_pid"].astype(str).str.strip() != ""]["orig_pid"].nunique())
        n_clusters_non_dup = int(sub[sub["split"] != "excluded_dup"]["patient_or_cluster_id"].nunique())
        n_l2_clusters = int(sub[sub["split"] != "excluded_dup"]["layer2_cluster_id"].nunique())
        source_summary.append({
            "source_dataset": src,
            "manifest_total": int(len(sub)),
            "excluded_dup_l1": excl_dup,
            "after_l1_dedup": after_l1_dedup,
            "excluded_leak_split2a": excl_leak,
            "usable_split": usable_split,
            "usable_split_2b": usable_split_2b,
            "real_orig_pids": n_orig_pid,
            "layer2_clusters_non_dup": n_l2_clusters,
            "final_patient_or_clusters_non_dup": n_clusters_non_dup,
        })
    pd.DataFrame(source_summary).to_csv(TAB_DIR / "01_source_dedup_patients.csv", index=False)

    # 5. Class distribution per source (raw manifest vs after L1 dedup)
    cls_rows = []
    for src in ["figshare", "brisc2025", "lgg_flair"]:
        sub = df[df["source_dataset"] == src]
        sub_nd = sub[sub["split"] != "excluded_dup"]
        for cls in ["glioma", "meningioma", "pituitary", "no_tumor"]:
            c_all = int((sub["class_label"] == cls).sum())
            c_nd = int((sub_nd["class_label"] == cls).sum())
            if c_all > 0:
                cls_rows.append({
                    "source_dataset": src,
                    "class_label": cls,
                    "count_manifest_all": c_all,
                    "count_after_l1_dedup": c_nd,
                    "excluded_dup_l1": c_all - c_nd,
                })
    pd.DataFrame(cls_rows).to_csv(TAB_DIR / "02_class_distribution_by_source.csv", index=False)

    # 6. Train/Val/Test distribution per class
    split_rows = []
    for scheme, src, col in [
        ("figshare_split", "figshare", "split"),
        ("brisc_split_2a_clean", "brisc2025", "split"),
        ("brisc_split_2b_reclustered", "brisc2025", "split_2b"),
        ("lgg_flair_ood", "lgg_flair", "split"),
    ]:
        sub = df[df["source_dataset"] == src]
        for cls in ["glioma", "meningioma", "pituitary", "no_tumor"]:
            csub = sub[sub["class_label"] == cls]
            if len(csub) == 0:
                continue
            vc = csub[col].value_counts().to_dict()
            split_rows.append({
                "scheme": scheme,
                "source_dataset": src,
                "class_label": cls,
                "train": int(vc.get("train", 0)),
                "val": int(vc.get("val", 0)),
                "test": int(vc.get("test", 0)),
                "ood_test": int(vc.get("ood_test", 0)),
                "excluded_dup": int(vc.get("excluded_dup", 0)),
                "excluded_leak": int(vc.get("excluded_leak", 0)),
                "total": int(len(csub)),
            })
    pd.DataFrame(split_rows).to_csv(TAB_DIR / "03_split_distribution_by_class.csv", index=False)

    # 7 & 10. Paths & Masks check
    path_mask_audit = check_paths_and_masks(df)
    pd.DataFrame([{"source_dataset": k, **v} for k, v in path_mask_audit["by_source"].items()]).to_csv(
        TAB_DIR / "04_mask_and_path_verification.csv", index=False
    )

    # 8 & 9. Overlaps
    overlaps = check_patient_overlaps(df)

    # 11. Training runs & scripts audit
    runs = audit_training_runs()
    pd.DataFrame(runs).to_csv(TAB_DIR / "05_actual_training_runs.csv", index=False)

    # Generate 6 figures
    figs = [
        plot_fig01_class_distribution(df),
        plot_fig02_split_distribution(df),
        plot_fig03_dedup_before_after(df, audit_json),
        plot_fig04_representative_classes(df),
        plot_fig05_mri_mask_overlay(df),
        plot_fig06_duplicate_near_duplicate(df),
    ]

    summary = {
        "manifest_path": str(manifest_path.relative_to(ROOT).as_posix()),
        "manifest_sha256": manifest_sha,
        "manifest_sha256_matches_lock": manifest_sha == audit_json.get("manifest_sha256"),
        "raw_file_counts": raw_counts,
        "source_dedup_and_patients": source_summary,
        "class_distribution": cls_rows,
        "split_distribution": split_rows,
        "path_and_mask_audit": path_mask_audit,
        "patient_and_source_overlaps": overlaps,
        "actual_training_runs_count": len(runs),
        "actual_training_runs": runs,
        "figures_generated": [str(p.relative_to(ROOT).as_posix()) for p in figs],
    }

    (OUT_DIR / "audit_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== DATASET AUDIT COMPLETED ===")
    print(f"Manifest SHA-256: {manifest_sha} (match={summary['manifest_sha256_matches_lock']})")
    print(f"Total manifest rows: {len(df)}")
    print(f"Raw counts: {raw_counts}")
    print(f"Missing imgs on disk: {path_mask_audit['img_missing_on_disk']}, Missing masks on disk: {path_mask_audit['mask_missing_on_disk']}")
    print(f"Decode sample ({path_mask_audit['decode_sample_size']}): unreadable_img={path_mask_audit['decode_img_unreadable']}, shape_mismatch={path_mask_audit['decode_shape_mismatch']}, empty_flag_mismatch={path_mask_audit['decode_empty_flag_mismatch']}")
    print(f"Overlaps Figshare split: {overlaps['figshare_split']}")
    print(f"Overlaps BRISC split 2a: {overlaps['brisc_split_clean_official']}")
    print(f"Overlaps BRISC split 2b: {overlaps['brisc_split_2b_reclustered']}")
    print(f"Figshare vs BRISC: {overlaps['figshare_vs_brisc_overlap']}")
    print(f"Training runs found in outputs/cls/: {len(runs)}")
    print(f"Figures saved: {len(figs)} in {FIG_DIR.relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()

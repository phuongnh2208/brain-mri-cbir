"""Bổ sung cuối cùng cho Giai đoạn 1 (01_dataset_audit):
1. Phân bố 2.194 ảnh BRISC chưa phát hiện liên kết với Figshare theo lớp, mask hợp lệ và split.
2. Điều tra & trực quan hóa đối chiếu 3 cặp ảnh NCC >= 0,98 không đồng thuận nhãn (không sửa nhãn).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import verify_dedup_links as vdl  # noqa: E402

OUT_DIR = ROOT / "outputs" / "thesis_experiments" / "01_dataset_audit"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def main() -> None:
    df = pd.read_csv(ROOT / "data/processed/master_manifest.csv", keep_default_na=False)
    map_df = pd.read_csv(TAB_DIR / "07_brisc_figshare_ncc_mapping.csv", keep_default_na=False)

    fig_df = df[df["source_dataset"] == "figshare"].reset_index(drop=True)
    bri_df = df[df["source_dataset"] == "brisc2025"].reset_index(drop=True)
    fig_pids = set(fig_df["orig_pid"])
    fig_by_id = {r["image_id"]: r for _, r in fig_df.iterrows()}

    # ---- 1. Breakdown of 2,194 non-dup BRISC images NOT linked to Figshare
    bri_unlinked = bri_df[
        (bri_df["split"] != "excluded_dup") & (~bri_df["patient_or_cluster_id"].isin(fig_pids))
    ].copy()
    assert len(bri_unlinked) == 2194, f"Expected 2194 unlinked BRISC images, got {len(bri_unlinked)}"

    rows_2194 = []
    for cls in ["glioma", "meningioma", "pituitary", "no_tumor"]:
        sub = bri_unlinked[bri_unlinked["class_label"] == cls]
        has_mask = (sub["has_mask"].astype(str).str.lower() == "true") & (
            sub["is_empty_mask"].astype(str).str.lower() == "false"
        )
        vc2a = sub["split"].value_counts().to_dict()
        vc2b = sub["split_2b"].value_counts().to_dict()
        rows_2194.append({
            "class_label": cls,
            "total_unlinked": int(len(sub)),
            "pct_of_2194": round(100.0 * len(sub) / len(bri_unlinked), 2),
            "valid_non_empty_masks": int(has_mask.sum()),
            "no_mask_or_empty": int(len(sub) - has_mask.sum()),
            "unique_clusters": int(sub["patient_or_cluster_id"].nunique()),
            "split2a_train": int(vc2a.get("train", 0)),
            "split2a_val": int(vc2a.get("val", 0)),
            "split2a_test": int(vc2a.get("test", 0)),
            "split2a_excluded_leak": int(vc2a.get("excluded_leak", 0)),
            "split2b_train": int(vc2b.get("train", 0)),
            "split2b_val": int(vc2b.get("val", 0)),
            "split2b_test": int(vc2b.get("test", 0)),
        })
    df_2194 = pd.DataFrame(rows_2194)
    df_2194.to_csv(TAB_DIR / "10_brisc_unlinked_2194_breakdown.csv", index=False)

    # ---- 2. Investigate 3 pairs with NCC >= 0.98 and class mismatch
    bm = bri_df.merge(
        map_df[["brisc_image_id", "matched_figshare_image_id", "matched_figshare_pid", "ncc_score", "best_transformation", "best_transformation_id"]],
        left_on="image_id",
        right_on="brisc_image_id",
        how="left",
    )
    bm["ncc_score"] = bm["ncc_score"].astype(float)
    bm["fig_class"] = bm["matched_figshare_image_id"].map(lambda x: fig_by_id[x]["class_label"])
    mismatches = bm[(bm["ncc_score"] >= 0.98) & (bm["class_label"] != bm["fig_class"])].reset_index(drop=True)
    assert len(mismatches) == 3, f"Expected 3 class-mismatch pairs, got {len(mismatches)}"

    mis_rows = []
    fig, axes = plt.subplots(len(mismatches), 4, figsize=(14.0, 3.8 * len(mismatches)), dpi=300)
    if len(mismatches) == 1:
        axes = np.expand_dims(axes, 0)

    for idx, r in mismatches.iterrows():
        rf = fig_by_id[r["matched_figshare_image_id"]]
        im_fig = vdl.imread_gray(ROOT / rf["image_path"])
        mk_fig = vdl.imread_gray(ROOT / rf["mask_path"]) if str(rf["mask_path"]).strip() else None
        im_bri = vdl.imread_gray(ROOT / r["image_path"])
        mk_bri = vdl.imread_gray(ROOT / r["mask_path"]) if str(r["mask_path"]).strip() else None

        recomp_ncc, recomp_t = vdl.ncc_pair_8orient(im_bri, im_fig)
        mis_rows.append({
            "pair_index": idx + 1,
            "figshare_image_id": rf["image_id"],
            "figshare_pid": rf["orig_pid"],
            "figshare_class": rf["class_label"],
            "figshare_split": rf["split"],
            "figshare_has_mask": bool(mk_fig is not None),
            "brisc_image_id": r["image_id"],
            "brisc_class": r["class_label"],
            "brisc_plane": r["plane"],
            "brisc_split_2a": r["split"],
            "brisc_split_2b": r["split_2b"],
            "brisc_has_mask": bool(mk_bri is not None),
            "ncc_recomputed": round(recomp_ncc, 6),
            "transformation": vdl.D4_NAMES[recomp_t],
            "figshare_image_path": rf["image_path"],
            "brisc_image_path": r["image_path"],
        })

        def make_overlay(img: np.ndarray, msk: np.ndarray | None) -> np.ndarray:
            rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            if msk is not None:
                m = (msk > 127).astype(np.uint8)
                tint = rgb.copy()
                tint[m == 1] = [37, 99, 235]
                rgb = cv2.addWeighted(rgb, 0.65, tint, 0.35, 0)
                cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(rgb, cnts, -1, (250, 204, 21), 2)
            return rgb

        panels = [
            (im_fig, "gray", f"Figshare: {rf['image_id']}\nNhãn: {rf['class_label']} ({rf['orig_pid']})", f"split={rf['split']}"),
            (make_overlay(im_fig, mk_fig), None, "Figshare + Mặt nạ GT", f"Mask: {'Có' if mk_fig is not None else 'Không'}"),
            (im_bri, "gray", f"BRISC: {r['image_id']}\nNhãn: {r['class_label']} ({r['plane']})", f"NCC={recomp_ncc:.4f} | {vdl.D4_NAMES[recomp_t]}"),
            (make_overlay(im_bri, mk_bri), None, "BRISC + Mặt nạ GT", f"Mask: {'Có' if mk_bri is not None else 'Không'} | 2b={r['split_2b']}"),
        ]
        for c_i, (img_show, cmap, ttl, sub_lbl) in enumerate(panels):
            ax = axes[idx, c_i]
            ax.imshow(img_show, cmap=cmap)
            ax.set_title(ttl, fontsize=8.5, fontweight="bold")
            ax.set_xlabel(sub_lbl, fontsize=7.8, color="#334155")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        "Đối chiếu 3 cặp ảnh NCC ≥ 0,98 không đồng thuận nhãn giữa Figshare và BRISC 2025 (Ghi nhận khách quan, không sửa nhãn)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig_out = FIG_DIR / "fig08_ncc_class_mismatch_3pairs.png"
    fig.savefig(fig_out, bbox_inches="tight", dpi=300)
    plt.close(fig)

    pd.DataFrame(mis_rows).to_csv(TAB_DIR / "11_ncc_ge98_class_mismatch_3pairs.csv", index=False)
    (OUT_DIR / "stage1_addenda.json").write_text(
        json.dumps({"brisc_unlinked_2194": rows_2194, "class_mismatch_3pairs": mis_rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("=== STAGE 1 ADDENDA COMPLETED ===")
    print(df_2194.to_string(index=False))
    print("\n3 Class Mismatch Pairs:")
    for m in mis_rows:
        print(f"  #{m['pair_index']}: {m['figshare_image_id']} ({m['figshare_class']}) <-> {m['brisc_image_id']} ({m['brisc_class']}) | NCC={m['ncc_recomputed']} ({m['transformation']})")


if __name__ == "__main__":
    main()

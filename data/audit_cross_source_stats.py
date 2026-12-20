"""Thống kê chuyên sâu 2.086 cặp NCC >= 0,98, ma trận giao thoa xuyên nguồn
(Figshare x BRISC trên cả split & split_2b) và phân rã tập hợp chính xác
(144 / 2.086 / 1.408 / 3.662 — không cộng dồn trùng lặp).

Không sửa đổi dữ liệu gốc, master_manifest.csv hay bất kỳ split nào.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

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


def build_cross_matrix(
    brisc_sub: pd.DataFrame,
    fig_pid_to_split: dict[str, str],
    brisc_split_col: str,
    pid_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tạo 2 ma trận 3x3 (Figshare Train/Val/Test x BRISC Train/Val/Test):
    (1) Số ảnh BRISC liên kết, (2) Số PID Figshare duy nhất liên kết.
    """
    rows = ["train", "val", "test"]
    cols = ["train", "val", "test"]
    mat_img = pd.DataFrame(0, index=rows, columns=cols, dtype=int)
    mat_pid = pd.DataFrame(0, index=rows, columns=cols, dtype=int)

    sub = brisc_sub[brisc_sub[brisc_split_col].isin(cols)].copy()
    sub["fig_split"] = sub[pid_col].map(fig_pid_to_split)
    sub = sub[sub["fig_split"].isin(rows)]

    for r in rows:
        for c in cols:
            cell = sub[(sub["fig_split"] == r) & (sub[brisc_split_col] == c)]
            mat_img.loc[r, c] = int(len(cell))
            mat_pid.loc[r, c] = int(cell[pid_col].nunique())

    return mat_img, mat_pid


def plot_cross_source_heatmaps(matrices: dict[str, tuple[pd.DataFrame, pd.DataFrame]]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8), dpi=210)
    specs = [
        ("ncc_split2a", "Liên kết trực tiếp NCC ≥ 0,98\nFigshare (split) × BRISC (split 2a sạch)"),
        ("ncc_split2b", "Liên kết trực tiếp NCC ≥ 0,98\nFigshare (split) × BRISC (split_2b tái chia)"),
        ("l3_split2a", "Liên kết ước lượng NCC + DINOv2 (Cụm)\nFigshare (split) × BRISC (split 2a sạch)"),
        ("l3_split2b", "Liên kết ước lượng NCC + DINOv2 (Cụm)\nFigshare (split) × BRISC (split_2b tái chia)"),
    ]

    for ax, (key, title) in zip(axes.flat, specs):
        m_img, m_pid = matrices[key]
        arr = m_img.to_numpy(dtype=float)
        im = ax.imshow(arr, cmap="Blues", aspect="auto", vmin=0, vmax=max(arr.max(), 1) * 1.1)
        ax.set_title(title, fontsize=10, fontweight="bold", pad=10)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["BRISC Train", "BRISC Val", "BRISC Test"], fontsize=9)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(["Figshare Train", "Figshare Val", "Figshare Test"], fontsize=9)

        thresh = arr.max() * 0.55
        for i in range(3):
            for j in range(3):
                n_img = int(m_img.iat[i, j])
                n_pid = int(m_pid.iat[i, j])
                txt_col = "white" if n_img > thresh else "#0F172A"
                ax.text(
                    j,
                    i,
                    f"{n_img:,} ảnh\n({n_pid} PID)",
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="semibold",
                    color=txt_col,
                )

    fig.suptitle(
        "Ma trận giao thoa xuyên nguồn Figshare × BRISC 2025 (Minh chứng không được trộn 2 nguồn)",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout()
    out = FIG_DIR / "fig07_cross_source_overlap_matrix.png"
    fig.savefig(out, bbox_inches="tight", dpi=210)
    plt.close(fig)
    return out


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    df = pd.read_csv(ROOT / cfg["paths"]["manifest"], keep_default_na=False)
    map_df = pd.read_csv(TAB_DIR / "07_brisc_figshare_ncc_mapping.csv", keep_default_na=False)

    fig_df = df[df["source_dataset"] == "figshare"].reset_index(drop=True)
    bri_df = df[df["source_dataset"] == "brisc2025"].reset_index(drop=True)

    fig_id_to_cls = dict(zip(fig_df["image_id"], fig_df["class_label"]))
    fig_id_to_split = dict(zip(fig_df["image_id"], fig_df["split"]))
    fig_pid_to_split = dict(zip(fig_df["orig_pid"], fig_df["split"]))
    fig_pids_set = set(fig_df["orig_pid"])

    # Merge BRISC manifest metadata with exact NCC mapping
    bm = bri_df.merge(
        map_df[["brisc_image_id", "matched_figshare_image_id", "matched_figshare_pid", "ncc_score", "best_transformation"]],
        left_on="image_id",
        right_on="brisc_image_id",
        how="left",
    )
    bm["ncc_score"] = bm["ncc_score"].astype(float)
    bm["matched_figshare_class"] = bm["matched_figshare_image_id"].map(fig_id_to_cls)
    bm["matched_figshare_split"] = bm["matched_figshare_image_id"].map(fig_id_to_split)

    # =================== 3. DETAILED STATS OF 2,086 NCC >= 0.98 PAIRS ===================
    ge98 = bm[bm["ncc_score"] >= 0.98].copy()
    stats_2086 = {
        "total_pairs_ncc_ge_098": int(len(ge98)),
        "unique_brisc_image_ids": int(ge98["image_id"].nunique()),
        "unique_matched_figshare_image_ids": int(ge98["matched_figshare_image_id"].nunique()),
        "unique_matched_figshare_pids": int(ge98["matched_figshare_pid"].nunique()),
        "class_agreement_count": int((ge98["class_label"] == ge98["matched_figshare_class"]).sum()),
        "class_mismatch_count": int((ge98["class_label"] != ge98["matched_figshare_class"]).sum()),
        "by_brisc_class": ge98["class_label"].value_counts().to_dict(),
        "by_figshare_class": ge98["matched_figshare_class"].value_counts().to_dict(),
        "by_transformation": ge98["best_transformation"].value_counts().to_dict(),
        "by_figshare_split": ge98["matched_figshare_split"].value_counts().to_dict(),
        "by_brisc_orig_split": ge98["orig_split"].value_counts().to_dict(),
        "by_brisc_split_2a": ge98["split"].value_counts().to_dict(),
        "by_brisc_split_2b": ge98["split_2b"].value_counts().to_dict(),
    }

    # Export clean CSV breakdown for 2,086 pairs
    rows_2086 = []
    for k, v in stats_2086["by_brisc_class"].items():
        rows_2086.append({"category": "class_brisc", "key": k, "count": v})
    for k, v in stats_2086["by_transformation"].items():
        rows_2086.append({"category": "transformation_d4", "key": k, "count": v})
    for k, v in stats_2086["by_figshare_split"].items():
        rows_2086.append({"category": "figshare_split", "key": k, "count": v})
    for k, v in stats_2086["by_brisc_split_2a"].items():
        rows_2086.append({"category": "brisc_split_2a", "key": k, "count": v})
    for k, v in stats_2086["by_brisc_split_2b"].items():
        rows_2086.append({"category": "brisc_split_2b", "key": k, "count": v})
    pd.DataFrame(rows_2086).to_csv(TAB_DIR / "08_ncc_ge98_detailed_stats.csv", index=False)

    # =================== 4. CROSS-SOURCE OVERLAP MATRICES ===================
    ge98_non_dup = ge98[ge98["split"] != "excluded_dup"]
    l3_linked_non_dup = bm[(bm["split"] != "excluded_dup") & (bm["patient_or_cluster_id"].isin(fig_pids_set))]

    matrices = {
        "ncc_split2a": build_cross_matrix(ge98_non_dup, fig_pid_to_split, "split", "matched_figshare_pid"),
        "ncc_split2b": build_cross_matrix(ge98_non_dup, fig_pid_to_split, "split_2b", "matched_figshare_pid"),
        "l3_split2a": build_cross_matrix(l3_linked_non_dup, fig_pid_to_split, "split", "patient_or_cluster_id"),
        "l3_split2b": build_cross_matrix(l3_linked_non_dup, fig_pid_to_split, "split_2b", "patient_or_cluster_id"),
    }

    matrix_rows = []
    matrices_json = {}
    for key, (m_img, m_pid) in matrices.items():
        matrices_json[key] = {
            "images": m_img.to_dict(),
            "unique_pids": m_pid.to_dict(),
            "total_images": int(m_img.to_numpy().sum()),
        }
        for r in ["train", "val", "test"]:
            for c in ["train", "val", "test"]:
                matrix_rows.append({
                    "matrix_type": key,
                    "figshare_split": r,
                    "brisc_split": c,
                    "brisc_images": int(m_img.loc[r, c]),
                    "unique_figshare_pids": int(m_pid.loc[r, c]),
                })
    pd.DataFrame(matrix_rows).to_csv(TAB_DIR / "09_cross_source_overlap_matrices.csv", index=False)
    fig07_path = plot_cross_source_heatmaps(matrices)

    # =================== 5. EXACT SET-THEORETIC DECOMPOSITION (144 / 2086 / 1408 / 3662) ===================
    # Extract DINOv2 direct edges on GPU to compute exact set intersections (no guessing!)
    bri_nd = bm[bm["split"] != "excluded_dup"].reset_index(drop=True)
    emb_fig = vdl.extract_dinov2_embeddings([ROOT / p for p in fig_df["image_path"]], cfg)
    emb_bri = vdl.extract_dinov2_embeddings([ROOT / p for p in bri_nd["image_path"]], cfg)
    sim_bf = emb_bri @ emb_fig.T
    best_f_cos = sim_bf.max(axis=1)
    best_f_arg = sim_bf.argmax(axis=1)

    fig_cls_arr = fig_df["class_label"].values
    direct_l3_ids = set()
    direct_l3_all_cos_ge965_ids = set()
    for i in range(len(bri_nd)):
        j = int(best_f_arg[i])
        if float(best_f_cos[i]) >= 0.965 and bri_nd["class_label"].iat[i] == fig_cls_arr[j]:
            iid = bri_nd["image_id"].iat[i]
            direct_l3_all_cos_ge965_ids.add(iid)
            if float(bri_nd["ncc_score"].iat[i]) < 0.98:
                direct_l3_ids.add(iid)

    set_A_dup144 = set(bm[bm["split"] == "excluded_dup"]["image_id"])
    set_B_ncc2086 = set(bm[bm["ncc_score"] >= 0.98]["image_id"])
    set_B_non_dup = set_B_ncc2086 - set_A_dup144
    set_B_in_dup = set_B_ncc2086 & set_A_dup144

    set_L2_cluster_fig = set(bri_nd[bri_nd["layer2_cluster_id"].isin(fig_pids_set)]["image_id"])
    set_indirect_L2_bridge = set_L2_cluster_fig - set_B_non_dup

    set_D_final3662 = set(bri_nd[bri_nd["patient_or_cluster_id"].isin(fig_pids_set)]["image_id"])
    set_added_in_L3 = set_D_final3662 - set_L2_cluster_fig

    # Exact disjoint partition of D (3,662):
    part_1_direct_L2 = set_B_non_dup                                      # NCC >= 0.98 (non-dup)
    part_2_indirect_L2_and_direct_L3 = set_indirect_L2_bridge & direct_l3_ids
    part_3_indirect_L2_only = set_indirect_L2_bridge - direct_l3_ids
    part_4_new_L3_direct = set_added_in_L3 & direct_l3_ids
    part_5_new_L3_indirect_bridge = set_added_in_L3 - direct_l3_ids
    # Also check if any direct_l3_ids were NOT merged into fig_* (e.g. blocked by can_merge if already fig_ vs fig_? Shouldn't happen since not in L2 fig)
    direct_l3_not_in_D = direct_l3_ids - set_D_final3662

    assert len(set_D_final3662) == (
        len(part_1_direct_L2)
        + len(part_2_indirect_L2_and_direct_L3)
        + len(part_3_indirect_L2_only)
        + len(part_4_new_L3_direct)
        + len(part_5_new_L3_indirect_bridge)
    ), "Partition sum mismatch!"

    set_decomp = {
        "A_exact_pixel_dups_L1": len(set_A_dup144),
        "B_all_ncc_ge_098": len(set_B_ncc2086),
        "B_inter_A_ncc_ge_098_that_are_also_L1_dups": len(set_B_in_dup),
        "B_minus_A_non_dup_direct_ncc_ge_098": len(set_B_non_dup),
        "C_direct_dinov2_cos_ge_0965_and_ncc_lt_098_non_dup": len(direct_l3_ids),
        "C_all_direct_dinov2_cos_ge_0965_including_ncc_ge_098": len(direct_l3_all_cos_ge965_ids),
        "C_inter_B_non_dup_overlap": len(direct_l3_all_cos_ge965_ids & set_B_non_dup),
        "D_total_non_dup_brisc_linked_to_226_figshare_pids": len(set_D_final3662),
        "unique_figshare_pids_in_D": int(bri_nd[bri_nd["image_id"].isin(set_D_final3662)]["patient_or_cluster_id"].nunique()),
        "disjoint_partition_of_D_3662": {
            "1_direct_L2_ncc_ge_098_non_dup": len(part_1_direct_L2),
            "2_indirect_L2_bridge_also_direct_L3": len(part_2_indirect_L2_and_direct_L3),
            "3_indirect_L2_bridge_only": len(part_3_indirect_L2_only),
            "4_new_in_L3_via_direct_dinov2_edge": len(part_4_new_L3_direct),
            "5_new_in_L3_via_indirect_brisc_bridge": len(part_5_new_L3_indirect_bridge),
            "sum_check": (
                len(part_1_direct_L2)
                + len(part_2_indirect_L2_and_direct_L3)
                + len(part_3_indirect_L2_only)
                + len(part_4_new_L3_direct)
                + len(part_5_new_L3_indirect_bridge)
            ),
        },
        "direct_l3_edges_not_in_D_check": len(direct_l3_not_in_D),
        "total_unique_brisc_images_in_A_union_D": len(set_A_dup144 | set_D_final3662),
        "brisc_non_dup_not_linked_to_figshare": len(set(bri_nd["image_id"]) - set_D_final3662),
    }

    out_payload = {
        "ncc_ge_098_detailed_stats": stats_2086,
        "cross_source_overlap_matrices": matrices_json,
        "set_decomposition": set_decomp,
        "fig07_path": str(fig07_path.relative_to(ROOT).as_posix()),
    }
    (OUT_DIR / "cross_source_and_set_audit.json").write_text(
        json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== CROSS-SOURCE & SET AUDIT COMPLETED ===")
    print("2086 stats:", json.dumps(stats_2086, ensure_ascii=False))
    print("Set decomposition:", json.dumps(set_decomp, indent=2, ensure_ascii=False))
    for k, (mi, mp) in matrices.items():
        print(f"\n--- Matrix {k} (Images) ---\n{mi}")
        print(f"--- Matrix {k} (Unique PIDs) ---\n{mp}")


if __name__ == "__main__":
    main()

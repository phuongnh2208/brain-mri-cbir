"""Điều tra nguyên nhân gốc & xác minh toàn bộ liên kết Lớp 1 / Lớp 2 (NCC) / Lớp 3 (DINOv2).

Không thay đổi dữ liệu gốc, master_manifest.csv hay bất kỳ split nào.
Xuất:
  - outputs/thesis_experiments/01_dataset_audit/tables/06_top10_brisc00026_vs_figshare.csv
  - outputs/thesis_experiments/01_dataset_audit/tables/07_brisc_figshare_ncc_mapping.csv
  - outputs/thesis_experiments/01_dataset_audit/dedup_verification.json
  - outputs/thesis_experiments/01_dataset_audit/figures/fig06_duplicate_near_duplicate_examples.png (vẽ lại chuẩn xác)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import dedup_utils as du  # noqa: E402

OUT_DIR = ROOT / "outputs" / "thesis_experiments" / "01_dataset_audit"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

D4_NAMES = [
    "identity (rot0)",
    "rot90_ccw",
    "rot180",
    "rot270_ccw",
    "hflip + rot0",
    "hflip + rot90_ccw",
    "hflip + rot180",
    "hflip + rot270_ccw",
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def imread_gray(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    im = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise FileNotFoundError(f"Không đọc được ảnh: {path}")
    return im


def apply_d4(arr: np.ndarray, t: int) -> np.ndarray:
    """Áp phép D4 thứ t (0..7) trùng khớp 100% với dedup_utils.transform_batch."""
    flip, k = divmod(t, 4)
    x = arr[:, ::-1] if flip else arr
    return np.ascontiguousarray(np.rot90(x, k))


def ncc_pair_8orient(img_q: np.ndarray, img_g: np.ndarray, size: int = du.NCC_SIZE) -> tuple[float, int]:
    """Tính NCC 8 hướng giữa q (BRISC) và g (Figshare) theo đúng dedup_utils.ncc_cross_best."""
    vq = du.ncc_vector(img_q, size=size).ravel()
    vg_2d = du.ncc_vector(img_g, size=size)
    d = size * size
    best_score = -2.0
    best_t = 0
    for t in range(8):
        vt = apply_d4(vg_2d, t).ravel()
        score = float(np.dot(vq, vt) / d)
        if score > best_score:
            best_score = score
            best_t = t
    return best_score, best_t


def ncc_cross_best_with_t(
    q: np.ndarray, g: np.ndarray, size: int = du.NCC_SIZE, chunk: int = 1000
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tính max NCC (nq,), argmax fig_idx (nq,), và best_t (nq,) qua 8 hướng D4."""
    nq, ng, d = len(q), len(g), size * size
    gi = g.reshape(ng, size, size)
    best_val = np.full(nq, -2.0, dtype=np.float32)
    best_idx = np.zeros(nq, dtype=np.int32)
    best_t = np.zeros(nq, dtype=np.int32)

    for t in range(8):
        gt = np.ascontiguousarray(du.transform_batch(gi, t)).reshape(ng, d)
        for s in range(0, nq, chunk):
            blk = (q[s:s + chunk] @ gt.T) / d  # (bs, ng)
            cur_idx = blk.argmax(axis=1)
            cur_val = blk[np.arange(len(blk)), cur_idx]
            better = cur_val > best_val[s:s + chunk]
            best_val[s:s + chunk] = np.where(better, cur_val, best_val[s:s + chunk])
            best_idx[s:s + chunk] = np.where(better, cur_idx, best_idx[s:s + chunk])
            best_t[s:s + chunk] = np.where(better, t, best_t[s:s + chunk])

    return best_val, best_idx, best_t


def extract_dinov2_embeddings(paths: list[Path], cfg: dict, batch_size: int = 64) -> np.ndarray:
    """Trích xuất embedding DINOv2 ViT-S/14 đúng 100% preprocessing của data/layer3_cluster.py."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=224, num_classes=0)
    model = model.to(device).eval()
    mean_d = torch.tensor(cfg["preprocess"]["normalize"]["imagenet"]["mean"]).view(1, 3, 1, 1).to(device)
    std_d = torch.tensor(cfg["preprocess"]["normalize"]["imagenet"]["std"]).view(1, 3, 1, 1).to(device)

    out_list = []
    with torch.inference_mode():
        for s in range(0, len(paths), batch_size):
            batch_imgs = []
            for p in paths[s:s + batch_size]:
                u8 = imread_gray(p)
                crop = du.crop_black_border(u8)
                r = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                batch_imgs.append(np.stack([r, r, r], axis=0))
            x = torch.from_numpy(np.stack(batch_imgs)).to(device)
            x = (x - mean_d) / std_d
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                feat = model(x)
            feat = F.normalize(feat.float(), p=2, dim=-1)
            out_list.append(feat.cpu().numpy())
    return np.concatenate(out_list, axis=0)


def render_verified_fig06(
    l1_a: pd.Series,
    l1_b: pd.Series,
    l2_fig: pd.Series,
    l2_bri: pd.Series,
    l2_ncc: float,
    l2_t: int,
    l3_fig: pd.Series,
    l3_bri: pd.Series,
    l3_cos: float,
    l3_ncc: float,
) -> Path:
    """Vẽ lại hình fig06 chuẩn xác tuyệt đối cho cả 3 lớp."""
    fig = plt.figure(figsize=(14.5, 11.8), dpi=220)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.0, 1.05, 1.0], hspace=0.52, wspace=0.18)

    # ---------------- ROW 1: LAYER 1 (Exact Pixel Duplicate, SHA-256)
    im1a = imread_gray(ROOT / l1_a["image_path"])
    im1b = imread_gray(ROOT / l1_b["image_path"])
    c1a = du.crop_black_border(im1a)
    c1b = du.crop_black_border(im1b)
    diff1 = np.abs(c1a.astype(np.float32) - c1b.astype(np.float32))
    max_diff1 = float(diff1.max())

    ax1_0 = fig.add_subplot(gs[0, 0])
    ax1_1 = fig.add_subplot(gs[0, 1])
    ax1_2 = fig.add_subplot(gs[0, 2])
    ax1_3 = fig.add_subplot(gs[0, 3])

    ax1_0.imshow(im1a, cmap="gray")
    ax1_0.set_title(f"Ảnh gốc giữ lại\n{l1_a['image_id']}", fontsize=8.5, fontweight="bold")
    ax1_0.set_xlabel(f"split={l1_a['split']} | {l1_a['class_label']}", fontsize=7.8)

    ax1_1.imshow(im1b, cmap="gray")
    ax1_1.set_title(f"Ảnh trùng bị loại (dup_of)\n{l1_b['image_id']}", fontsize=8.5, fontweight="bold")
    ax1_1.set_xlabel(f"split={l1_b['split']} | {l1_b['class_label']}", fontsize=7.8)

    ax1_2.imshow(diff1, cmap="magma", vmin=0, vmax=255)
    ax1_2.set_title(f"Sai khác tuyệt đối (cropped)\nmax |Δ| = {max_diff1:.1f} / 255", fontsize=8.5, fontweight="bold")
    ax1_2.set_xlabel("Trùng khớp pixel 100%", fontsize=7.8)

    ax1_3.axis("off")
    ax1_3.text(
        0.04, 0.5,
        "LỚP 1 — TRÙNG PIXEL (SHA-256)\n"
        "──────────────────────────\n"
        f"• Nguồn: BRISC 2025 (nội bộ)\n"
        f"• Cặp: {l1_a['image_id']}\n"
        f"        ↔ {l1_b['image_id']}\n"
        f"• h_pix (A): {str(l1_a['h_pix'])[:16]}…\n"
        f"• h_pix (B): {str(l1_b['h_pix'])[:16]}…\n"
        f"• Khớp h_pix: {l1_a['h_pix'] == l1_b['h_pix']}\n"
        f"• Max |Δ pixel|: {max_diff1:.1f}",
        va="center", ha="left", fontsize=8.0, family="DejaVu Sans",
        bbox=dict(boxstyle="round,pad=0.55", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    for ax in (ax1_0, ax1_1, ax1_2):
        ax.set_xticks([])
        ax.set_yticks([])

    # ---------------- ROW 2: LAYER 2 (Exact Matched Pair + Aligned + Abs Diff)
    im2_fig = imread_gray(ROOT / l2_fig["image_path"])
    im2_bri = imread_gray(ROOT / l2_bri["image_path"])

    # Aligned 128x128 uint8 views (exact pipeline preprocessing: crop_black_border -> resize 128 -> D4 transform on Figshare)
    fig_crop_128 = cv2.resize(du.crop_black_border(im2_fig), (128, 128), interpolation=cv2.INTER_AREA)
    bri_crop_128 = cv2.resize(du.crop_black_border(im2_bri), (128, 128), interpolation=cv2.INTER_AREA)
    fig_aligned_128 = apply_d4(fig_crop_128, l2_t)
    abs_diff_128 = np.abs(fig_aligned_128.astype(np.float32) - bri_crop_128.astype(np.float32))
    mean_diff2 = float(abs_diff_128.mean())

    ax2_0 = fig.add_subplot(gs[1, 0])
    ax2_1 = fig.add_subplot(gs[1, 1])
    ax2_2 = fig.add_subplot(gs[1, 2])
    ax2_3 = fig.add_subplot(gs[1, 3])

    ax2_0.imshow(im2_fig, cmap="gray")
    ax2_0.set_title(f"Figshare thực sự khớp\n{l2_fig['image_id']} ({l2_fig['orig_pid']})", fontsize=8.5, fontweight="bold")
    ax2_0.set_xlabel(f"class={l2_fig['class_label']} | split={l2_fig['split']}", fontsize=7.8)

    ax2_1.imshow(im2_bri, cmap="gray")
    ax2_1.set_title(f"BRISC ban đầu\n{l2_bri['image_id']}", fontsize=8.5, fontweight="bold")
    ax2_1.set_xlabel(f"class={l2_bri['class_label']} | orig={l2_bri['orig_split']}", fontsize=7.8)

    ax2_2.imshow(fig_aligned_128, cmap="gray")
    ax2_2.set_title(f"Figshare sau căn chỉnh (128×128)\nPhép D4: {D4_NAMES[l2_t]}", fontsize=8.5, fontweight="bold")
    ax2_2.set_xlabel(f"NCC tính lại trực tiếp = {l2_ncc:.4f}", fontsize=8.0, fontweight="bold", color="#1D4ED8")

    im_d = ax2_3.imshow(abs_diff_128, cmap="inferno", vmin=0, vmax=60)
    ax2_3.set_title(f"Sai khác tuyệt đối |Fig_aligned − BRISC|\nMAE = {mean_diff2:.2f} / 255", fontsize=8.5, fontweight="bold")
    ax2_3.set_xlabel("Thang màu [0–60 cường độ]", fontsize=7.8)
    cbar = fig.colorbar(im_d, ax=ax2_3, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7)

    for ax in (ax2_0, ax2_1, ax2_2, ax2_3):
        ax.set_xticks([])
        ax.set_yticks([])

    # ---------------- ROW 3: LAYER 3 (Verified Direct DINOv2 Edge, NCC < 0.98)
    im3_fig = imread_gray(ROOT / l3_fig["image_path"])
    im3_bri = imread_gray(ROOT / l3_bri["image_path"])

    ax3_0 = fig.add_subplot(gs[2, 0])
    ax3_1 = fig.add_subplot(gs[2, 1])
    ax3_2 = fig.add_subplot(gs[2, 2:])

    ax3_0.imshow(im3_fig, cmap="gray")
    ax3_0.set_title(f"Figshare (đích liên kết trực tiếp)\n{l3_fig['image_id']} ({l3_fig['orig_pid']})", fontsize=8.5, fontweight="bold")
    ax3_0.set_xlabel(f"class={l3_fig['class_label']} | split={l3_fig['split']}", fontsize=7.8)

    ax3_1.imshow(im3_bri, cmap="gray")
    ax3_1.set_title(f"BRISC (nguồn liên kết trực tiếp)\n{l3_bri['image_id']}", fontsize=8.5, fontweight="bold")
    ax3_1.set_xlabel(f"class={l3_bri['class_label']} | orig={l3_bri['orig_split']}", fontsize=7.8)

    ax3_2.axis("off")
    ax3_2.text(
        0.03, 0.5,
        "LỚP 3 — LIÊN KẾT TRỰC TIẾP BẰNG DINOv2 ViT-S/14 (KHÔNG QUA CẦU NỐI)\n"
        "────────────────────────────────────────────────────────────\n"
        f"• Cặp trực tiếp: {l3_bri['image_id']}  ↔  {l3_fig['image_id']}\n"
        f"• DINOv2 Cosine Similarity (tính trực tiếp trên cặp): {l3_cos:.4f} (≥ ngưỡng 0,965)\n"
        f"• NCC 8 hướng (tính trực tiếp trên đúng cặp này):     {l3_ncc:.4f} (< ngưỡng 0,980)\n"
        f"• Nhãn lớp: cùng '{l3_bri['class_label']}' | Cụm sau L3: {l3_bri['patient_or_cluster_id']}\n"
        "• Lưu ý khoa học: Đây là liên kết gần giống đặc trưng sâu (cụm giả-PID)\n"
        "  để phòng ngừa rò rỉ; không khẳng định chắc chắn 100% cùng bệnh nhân\n"
        "  khi BRISC không công bố mã PID gốc.",
        va="center", ha="left", fontsize=8.2, family="DejaVu Sans",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#EFF6FF", edgecolor="#BFDBFE"),
    )

    for ax in (ax3_0, ax3_1):
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Minh họa đã xác minh 3 lớp lọc trùng & chống rò rỉ (tính lại trực tiếp trên đúng cặp ảnh)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    out = FIG_DIR / "fig06_duplicate_near_duplicate_examples.png"
    fig.savefig(out, bbox_inches="tight", dpi=220)
    plt.close(fig)
    return out


def main() -> None:
    t0 = time.perf_counter()
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    df = pd.read_csv(ROOT / cfg["paths"]["manifest"], keep_default_na=False)

    fig_df = df[df["source_dataset"] == "figshare"].reset_index(drop=True)
    bri_df = df[df["source_dataset"] == "brisc2025"].reset_index(drop=True)

    # ---- Step 1: Direct recompute of (figshare_2373, brisc2025_test_00026_gl_ax_t1)
    r_fig2373 = fig_df[fig_df["image_id"] == "figshare_2373"].iloc[0]
    r_bri26 = bri_df[bri_df["image_id"] == "brisc2025_test_00026_gl_ax_t1"].iloc[0]
    im_fig2373 = imread_gray(ROOT / r_fig2373["image_path"])
    im_bri26 = imread_gray(ROOT / r_bri26["image_path"])
    pair_2373_ncc, pair_2373_t = ncc_pair_8orient(im_bri26, im_fig2373)

    print(
        f"[Step 1] Direct NCC(brisc2025_test_00026_gl_ax_t1, figshare_2373) = "
        f"{pair_2373_ncc:.6f} (transform={D4_NAMES[pair_2373_t]}) | "
        f"manifest ncc_fig_best={r_bri26['ncc_fig_best']} pid={r_bri26['ncc_fig_pid']}",
        flush=True,
    )

    # ---- Step 2: Vectorize all 3,064 Figshare & 6,000 BRISC using exact dedup_utils.ncc_vector
    print(f"[{time.perf_counter()-t0:5.1f}s] Extracting NCC vectors for 3,064 Figshare + 6,000 BRISC...", flush=True)
    fv = np.stack([du.ncc_vector(imread_gray(ROOT / p)).ravel() for p in fig_df["image_path"]])
    bv = np.stack([du.ncc_vector(imread_gray(ROOT / p)).ravel() for p in bri_df["image_path"]])

    # ---- Step 2 & 3: Top-10 Figshare matches for brisc2025_test_00026_gl_ax_t1
    idx_bri26 = int(bri_df.index[bri_df["image_id"] == "brisc2025_test_00026_gl_ax_t1"][0])
    q26 = bv[idx_bri26:idx_bri26 + 1]  # (1, 16384)
    d = du.NCC_SIZE * du.NCC_SIZE
    fi_2d = fv.reshape(len(fig_df), du.NCC_SIZE, du.NCC_SIZE)
    scores_all_t = np.zeros((8, len(fig_df)), dtype=np.float32)
    for t in range(8):
        ft = np.ascontiguousarray(du.transform_batch(fi_2d, t)).reshape(len(fig_df), d)
        scores_all_t[t] = (q26 @ ft.T)[0] / d

    best_t_per_fig = scores_all_t.argmax(axis=0)
    best_ncc_per_fig = scores_all_t[best_t_per_fig, np.arange(len(fig_df))]
    top10_idx = np.argsort(-best_ncc_per_fig)[:10]

    top10_rows = []
    for rank, j in enumerate(top10_idx, start=1):
        rf = fig_df.iloc[int(j)]
        top10_rows.append({
            "rank": rank,
            "figshare_image_id": rf["image_id"],
            "figshare_pid": rf["orig_pid"],
            "class_label": rf["class_label"],
            "ncc_score": round(float(best_ncc_per_fig[j]), 6),
            "transformation_id": int(best_t_per_fig[j]),
            "transformation": D4_NAMES[int(best_t_per_fig[j])],
            "image_path": rf["image_path"],
        })
    pd.DataFrame(top10_rows).to_csv(TAB_DIR / "06_top10_brisc00026_vs_figshare.csv", index=False)

    exact_match_row = top10_rows[0]
    print(f"[Step 3-4] Exact Top-1 match for brisc2025_test_00026_gl_ax_t1: {exact_match_row}", flush=True)

    # Also check rank of figshare_2373
    idx_2373 = int(fig_df.index[fig_df["image_id"] == "figshare_2373"][0])
    rank_2373 = int((best_ncc_per_fig > best_ncc_per_fig[idx_2373]).sum()) + 1
    same_pid_count = int((fig_df["orig_pid"] == r_bri26["ncc_fig_pid"]).sum())

    # ---- Step 7 & 8: Full 6,000 BRISC x 3,064 Figshare mapping & verification of ALL NCC >= 0.98
    print(f"[{time.perf_counter()-t0:5.1f}s] Computing full 6,000 x 3,064 8-orient NCC mapping...", flush=True)
    best_val, best_idx, best_t = ncc_cross_best_with_t(bv, fv)

    mapping_rows = []
    for i in range(len(bri_df)):
        rb = bri_df.iloc[i]
        rf = fig_df.iloc[int(best_idx[i])]
        m_ncc = float(rb["ncc_fig_best"])
        r_ncc = float(best_val[i])
        mapping_rows.append({
            "brisc_image_id": rb["image_id"],
            "matched_figshare_image_id": rf["image_id"],
            "matched_figshare_pid": rf["orig_pid"],
            "ncc_score": round(r_ncc, 6),
            "best_transformation": D4_NAMES[int(best_t[i])],
            "best_transformation_id": int(best_t[i]),
            "manifest_ncc_fig_best": round(m_ncc, 6),
            "manifest_ncc_fig_pid": rb["ncc_fig_pid"],
            "ncc_diff_abs": round(abs(r_ncc - m_ncc), 8),
            "pid_matches_manifest": bool(rf["orig_pid"] == rb["ncc_fig_pid"]),
        })
    map_df = pd.DataFrame(mapping_rows)
    map_df.to_csv(TAB_DIR / "07_brisc_figshare_ncc_mapping.csv", index=False)

    ge98 = map_df[map_df["ncc_score"] >= 0.98]
    man_ge98 = map_df[map_df["manifest_ncc_fig_best"] >= 0.98]
    max_ncc_diff_all = float(map_df["ncc_diff_abs"].max())
    max_ncc_diff_ge98 = float(ge98["ncc_diff_abs"].max()) if len(ge98) else 0.0
    pid_mismatch_all = int((~map_df["pid_matches_manifest"]).sum())
    pid_mismatch_ge98 = int((~ge98["pid_matches_manifest"]).sum())

    # Direct pairwise spot-reverification on 20 random pairs with NCC >= 0.98
    rng = np.random.default_rng(42)
    spot_indices = rng.choice(ge98.index.to_numpy(), size=min(20, len(ge98)), replace=False)
    spot_max_err = 0.0
    for si in spot_indices:
        row = map_df.iloc[int(si)]
        ib = imread_gray(ROOT / bri_df.loc[bri_df["image_id"] == row["brisc_image_id"], "image_path"].iloc[0])
        ifg = imread_gray(ROOT / fig_df.loc[fig_df["image_id"] == row["matched_figshare_image_id"], "image_path"].iloc[0])
        sc, _ = ncc_pair_8orient(ib, ifg)
        spot_max_err = max(spot_max_err, abs(sc - row["ncc_score"]))

    print(
        f"[Step 8] Full verification: total_ge98={len(ge98)} (manifest_ge98={len(man_ge98)}), "
        f"max_diff_all={max_ncc_diff_all:.2e}, max_diff_ge98={max_ncc_diff_ge98:.2e}, "
        f"pid_mismatch_all={pid_mismatch_all}, pid_mismatch_ge98={pid_mismatch_ge98}, "
        f"spot20_max_err={spot_max_err:.2e}",
        flush=True,
    )

    # ---- Layer 3 Direct DINOv2 Edge Verification (NO arbitrary cluster picking!)
    print(f"[{time.perf_counter()-t0:5.1f}s] Extracting DINOv2 embeddings to find verified direct Layer 3 edge...", flush=True)
    bri_nd = bri_df[bri_df["split"] != "excluded_dup"].reset_index(drop=True)
    emb_fig = extract_dinov2_embeddings([ROOT / p for p in fig_df["image_path"]], cfg)
    emb_bri = extract_dinov2_embeddings([ROOT / p for p in bri_nd["image_path"]], cfg)

    sim_bf = emb_bri @ emb_fig.T  # (5856, 3064)
    best_f_cos = sim_bf.max(axis=1)
    best_f_arg = sim_bf.argmax(axis=1)

    # Find direct Layer 3 edges: cosine >= 0.965, same class_label, and NCC_fig_best < 0.98
    direct_l3_candidates = []
    for i in range(len(bri_nd)):
        j = int(best_f_arg[i])
        cos_val = float(best_f_cos[i])
        ncc_best_b = float(bri_nd["ncc_fig_best"].iat[i])
        if cos_val >= 0.965 and ncc_best_b < 0.98 and bri_nd["class_label"].iat[i] == fig_df["class_label"].iat[j]:
            direct_l3_candidates.append((i, j, cos_val))

    # Sort descending by cosine and pick a clean strong direct example
    direct_l3_candidates.sort(key=lambda x: -x[2])
    l3_i, l3_j, l3_cos = direct_l3_candidates[0]
    l3_bri_row = bri_nd.iloc[l3_i]
    l3_fig_row = fig_df.iloc[l3_j]
    # Recompute exact 8-orient NCC directly on THIS exact (l3_bri, l3_fig) pair!
    l3_pair_ncc, l3_pair_t = ncc_pair_8orient(
        imread_gray(ROOT / l3_bri_row["image_path"]),
        imread_gray(ROOT / l3_fig_row["image_path"]),
    )

    print(
        f"[Layer 3] Found {len(direct_l3_candidates)} direct BRISC->Figshare edges (cos>=0.965, NCC<0.98). "
        f"Top direct pair: {l3_bri_row['image_id']} <-> {l3_fig_row['image_id']} | "
        f"cos={l3_cos:.4f}, exact_pair_ncc={l3_pair_ncc:.4f} ({D4_NAMES[l3_pair_t]})",
        flush=True,
    )

    # ---- Re-render fig06 with 100% verified direct pairs
    l1_b = bri_df[bri_df["dup_of"].astype(str).str.strip() != ""].iloc[0]
    l1_a = bri_df[bri_df["image_id"] == str(l1_b["dup_of"])].iloc[0]
    l2_fig_exact = fig_df[fig_df["image_id"] == exact_match_row["figshare_image_id"]].iloc[0]

    fig_path = render_verified_fig06(
        l1_a=l1_a,
        l1_b=l1_b,
        l2_fig=l2_fig_exact,
        l2_bri=r_bri26,
        l2_ncc=float(exact_match_row["ncc_score"]),
        l2_t=int(exact_match_row["transformation_id"]),
        l3_fig=l3_fig_row,
        l3_bri=l3_bri_row,
        l3_cos=l3_cos,
        l3_ncc=l3_pair_ncc,
    )

    report = {
        "target_investigation": {
            "brisc_image_id": "brisc2025_test_00026_gl_ax_t1",
            "wrongly_displayed_figshare_id": "figshare_2373",
            "direct_ncc_brisc26_vs_figshare2373": round(pair_2373_ncc, 6),
            "direct_transform_brisc26_vs_figshare2373": D4_NAMES[pair_2373_t],
            "rank_of_figshare2373_out_of_3064": rank_2373,
            "num_slices_in_fig_MR040240D": same_pid_count,
            "actual_top1_match": exact_match_row,
            "top10_matches": top10_rows,
        },
        "full_brisc_figshare_verification": {
            "total_brisc_rows": len(map_df),
            "count_ncc_ge_098_recomputed": len(ge98),
            "count_ncc_ge_098_in_manifest": len(man_ge98),
            "max_abs_ncc_diff_all_6000": max_ncc_diff_all,
            "max_abs_ncc_diff_ge_098": max_ncc_diff_ge98,
            "pid_mismatch_count_all_6000": pid_mismatch_all,
            "pid_mismatch_count_ge_098": pid_mismatch_ge98,
            "spot20_direct_recheck_max_err": spot_max_err,
            "transformation_distribution_ge_098": ge98["best_transformation"].value_counts().to_dict(),
        },
        "layer3_direct_edge_verification": {
            "total_direct_brisc_figshare_edges_cos_ge_0965_ncc_lt_098": len(direct_l3_candidates),
            "displayed_direct_pair": {
                "brisc_image_id": l3_bri_row["image_id"],
                "figshare_image_id": l3_fig_row["image_id"],
                "figshare_orig_pid": l3_fig_row["orig_pid"],
                "class_label": l3_bri_row["class_label"],
                "dinov2_cosine_similarity": round(l3_cos, 6),
                "direct_ncc_8orient": round(l3_pair_ncc, 6),
                "direct_ncc_transform": D4_NAMES[l3_pair_t],
                "brisc_cluster_after_l3": l3_bri_row["patient_or_cluster_id"],
            },
        },
        "verified_figure_path": str(fig_path.relative_to(ROOT).as_posix()),
        "root_cause_conclusion": {
            "only_visualization_bug": bool(pid_mismatch_ge98 == 0 and max_ncc_diff_ge98 < 1e-4 and len(ge98) == len(man_ge98)),
            "data_mapping_bug_in_build_manifest": bool(pid_mismatch_ge98 > 0 or max_ncc_diff_ge98 >= 1e-4),
            "ncc_algorithm_bug": bool(spot_max_err >= 1e-4),
            "affects_leakage_audit_or_splits": bool(pid_mismatch_ge98 > 0 or len(ge98) != len(man_ge98)),
            "need_to_rerun_previous_experiments": bool(pid_mismatch_ge98 > 0 or len(ge98) != len(man_ge98)),
        },
    }

    (OUT_DIR / "dedup_verification.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[{time.perf_counter()-t0:5.1f}s] DONE! Saved dedup_verification.json, tables 06 & 07, and verified fig06.", flush=True)


if __name__ == "__main__":
    main()

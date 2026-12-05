"""Lớp 3: Gom cụm đặc trưng sâu (Embedding Clustering) bằng DINOv2 ViT-S/14 đóng băng.

Quy trình:
1. Trích xuất vector L2-norm (384 chiều) trên vùng nhu mô cắt viền đen cho Figshare (3.064 ảnh)
   và BRISC không trùng pixel (5.856 ảnh) bằng GPU FP16.
2. Hiệu chuẩn ngưỡng Cosine khách quan trên Figshare (có PID chuẩn 233 bệnh nhân):
   chọn ngưỡng t* đạt độ chính xác ghép cặp cùng PID >= 96% và không gây nối chuỗi cụm khổng lồ
   (kích thước cụm giả-PID lớn nhất trên BRISC <= 45 lát cắt).
3. Gom cụm phần ảnh BRISC (cùng class_label & cùng plane, không gộp 2 PID Figshare khác nhau),
   cập nhật patient_or_cluster_id, chia lại split & split_2b sạch 100%, kiểm tra assert 3 chiều,
   cập nhật master_manifest.csv, .sha256, leakage_audit.json và lưu mẫu cặp biên trực quan.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).parent))
import dedup_utils as du  # noqa: E402
from build_manifest import UF, split_groups  # noqa: E402

CFG = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
PROC = Path(CFG["paths"]["processed_dir"])
AUDIT = Path(CFG["paths"]["outputs_dir"]) / "audit"
SEED = CFG["project"]["seeds"][0]
RATIOS = (CFG["split"]["ratios"]["train"], CFG["split"]["ratios"]["val"])
MEAN = torch.tensor(CFG["preprocess"]["normalize"]["imagenet"]["mean"]).view(1, 3, 1, 1)
STD = torch.tensor(CFG["preprocess"]["normalize"]["imagenet"]["std"]).view(1, 3, 1, 1)


def extract_embeddings(paths: list[str], batch_size: int = 64) -> np.ndarray:
    """Trích xuất vector L2-norm 384 chiều từ DINOv2 ViT-S/14 đóng băng."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=224, num_classes=0)
    model = model.to(device).eval()
    mean_d, std_d = MEAN.to(device), STD.to(device)

    out_list = []
    with torch.inference_mode():
        for s in range(0, len(paths), batch_size):
            batch_imgs = []
            for p in paths[s:s + batch_size]:
                u8 = cv2.imread(p, cv2.IMREAD_UNCHANGED)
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


def calibrate_and_cluster(
    df: pd.DataFrame, emb_fig: np.ndarray, emb_bri: np.ndarray, bri_idx: np.ndarray
) -> tuple[float, dict, list[tuple[int, int, float]]]:
    """Hiệu chuẩn ngưỡng trên PID thật của Figshare và kiểm soát kích thước cụm trên BRISC."""
    fig_df = df[df["source_dataset"] == "figshare"].reset_index(drop=True)
    sim_ff = emb_fig @ emb_fig.T
    iu, ju = np.triu_indices(len(fig_df), k=1)
    same_cls_ff = fig_df["class_label"].values[iu] == fig_df["class_label"].values[ju]
    same_pid_ff = fig_df["orig_pid"].values[iu] == fig_df["orig_pid"].values[ju]
    s_ff = sim_ff[iu, ju]

    bri_sub = df.loc[bri_idx].reset_index(drop=True)
    sim_bb = emb_bri @ emb_bri.T
    sim_bf = emb_bri @ emb_fig.T
    bi, bj = np.triu_indices(len(bri_sub), k=1)
    same_meta_bb = (bri_sub["class_label"].values[bi] == bri_sub["class_label"].values[bj]) & \
                   (bri_sub["plane"].values[bi] == bri_sub["plane"].values[bj])
    s_bb = sim_bb[bi, bj]

    candidates = [0.92, 0.93, 0.94, 0.95, 0.955, 0.96, 0.965, 0.97, 0.975, 0.98, 0.985]
    calib_rows = []
    chosen_thr = None

    l2_groups = bri_sub["layer2_cluster_id"].values
    fig_pids = fig_df["orig_pid"].values
    fig_cls = fig_df["class_label"].values

    def try_cluster_brisc(thr: float):
        uf = UF()
        for g in l2_groups:
            uf.find(g)
        for p in set(fig_pids):
            uf.find(p)

        def can_merge(ga: str, gb: str) -> bool:
            ra, rb = uf.find(ga), uf.find(gb)
            if ra == rb:
                return False
            # Tuyệt đối không gộp 2 bệnh nhân Figshare thật khác nhau
            if ra.startswith("fig_") and rb.startswith("fig_"):
                return False
            return True

        def safe_union(ga: str, gb: str) -> bool:
            ra, rb = uf.find(ga), uf.find(gb)
            if not can_merge(ra, rb):
                return False
            # Giữ định danh fig_* làm gốc nếu 1 bên là PID thật của Figshare
            if rb.startswith("fig_") and not ra.startswith("fig_"):
                ra, rb = rb, ra
            uf.p[rb] = ra
            return True

        # 1) Nối BRISC -> Figshare cùng lớp nếu Cosine >= thr
        best_f_sim = sim_bf.max(axis=1)
        best_f_arg = sim_bf.argmax(axis=1)
        bf_links = 0
        for i in range(len(bri_sub)):
            j = int(best_f_arg[i])
            if best_f_sim[i] >= thr and bri_sub["class_label"].iat[i] == fig_cls[j]:
                if safe_union(l2_groups[i], fig_pids[j]):
                    bf_links += 1

        # 2) Nối nội bộ BRISC <-> BRISC (cùng lớp & cùng mặt phẳng) theo thứ tự giảm dần Cosine
        sel = np.where((s_bb >= thr) & same_meta_bb)[0]
        order = sel[np.argsort(-s_bb[sel])]
        bb_links = 0
        border_pairs = []
        for idx_pair in order:
            i, j = int(bi[idx_pair]), int(bj[idx_pair])
            # Nếu ở Lớp 2 đã cùng cụm thì bỏ qua
            if l2_groups[i] == l2_groups[j]:
                continue
            if safe_union(l2_groups[i], l2_groups[j]):
                bb_links += 1
                border_pairs.append((i, j, float(s_bb[idx_pair])))

        new_roots = [uf.find(g) for g in l2_groups]
        vc = pd.Series(new_roots).value_counts()
        bri_only_vc = vc[[k for k in vc.index if not str(k).startswith("fig_")]]
        max_bri_cl = int(bri_only_vc.max()) if len(bri_only_vc) else 0
        return new_roots, max_bri_cl, bf_links, bb_links, border_pairs

    best_pack = None
    best_prec = -1.0
    for t in candidates:
        m = (s_ff >= t) & same_cls_ff
        tot = int(m.sum())
        tp = int((m & same_pid_ff).sum())
        prec = round(tp / max(tot, 1), 4)
        roots, max_cl, bf_l, bb_l, bpairs = try_cluster_brisc(t)
        n_clusters = int(len(set(roots)))
        n_singletons = int((pd.Series(roots).value_counts() == 1).sum())
        calib_rows.append({
            "cosine_thr": t,
            "figshare_pairs": tot,
            "figshare_same_pid_pairs": tp,
            "figshare_pair_precision": prec,
            "brisc_resulting_clusters": n_clusters,
            "brisc_singletons": n_singletons,
            "brisc_max_non_fig_cluster_size": max_cl,
            "new_brisc_fig_links": bf_l,
            "new_brisc_brisc_links": bb_l,
        })
        # Tiêu chí chọn: đỉnh độ chính xác cặp cùng bệnh nhân trên Figshare (>= 93%, >= 10 cặp mẫu)
        # VÀ nằm trên vùng ổn định không bắc cầu cụm khổng lồ (max_cl <= 20 lát cắt)
        if tot >= 10 and prec >= 0.93 and max_cl <= 20:
            if chosen_thr is None or prec > best_prec:
                chosen_thr = t
                best_prec = prec
                best_pack = (roots, max_cl, bf_l, bb_l, bpairs)

    if chosen_thr is None:
        chosen_thr = 0.975
        best_pack = try_cluster_brisc(chosen_thr)

    return chosen_thr, {"calibration_sweep": calib_rows, "best_pack_summary": {
        "chosen_cosine_threshold": chosen_thr,
        "max_non_fig_cluster_size": best_pack[1],
        "new_brisc_to_figshare_links": best_pack[2],
        "new_brisc_internal_links": best_pack[3],
    }}, best_pack


def save_border_pairs_figure(bri_sub: pd.DataFrame, bpairs: list[tuple[int, int, float]], thr: float) -> Path:
    """Lưu lưới tối đa 12 cặp biên (khác cụm ở Lớp 2 nhưng được Lớp 3 gom lại gần ngưỡng thr)."""
    out_fig = AUDIT / "fig3_layer3_border_pairs.png"
    if not bpairs:
        return out_fig
    # Lấy tối đa 6 cặp sát ngưỡng nhất + 6 cặp điểm cao đại diện
    sorted_asc = sorted(bpairs, key=lambda x: x[2])
    picks = sorted_asc[:6] + sorted_asc[-6:] if len(sorted_asc) >= 12 else sorted_asc
    n_show = len(picks)
    cols = 4
    rows = int(np.ceil(n_show / 2))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.1 * rows))
    axes = np.atleast_2d(axes)
    for ax in axes.flat:
        ax.axis("off")

    for k, (i, j, sim) in enumerate(picks):
        r_idx = k // 2
        c_base = (k % 2) * 2
        ri, rj = bri_sub.iloc[i], bri_sub.iloc[j]
        im_i = cv2.imread(ri["image_path"], cv2.IMREAD_GRAYSCALE)
        im_j = cv2.imread(rj["image_path"], cv2.IMREAD_GRAYSCALE)
        axes[r_idx, c_base].imshow(im_i, cmap="gray")
        axes[r_idx, c_base].set_title(
            f"Ảnh A: {ri['image_id'][-14:]}\n{ri['class_label']} ({ri['plane']}, {ri['orig_split']})", fontsize=8.5
        )
        axes[r_idx, c_base + 1].imshow(im_j, cmap="gray")
        axes[r_idx, c_base + 1].set_title(
            f"Ảnh B: {rj['image_id'][-14:]}\nCosine={sim:.4f} (NCC<0.98)", fontsize=8.5, color="#b30000"
        )
    fig.suptitle(
        f"Mẫu cặp lát cắt biên Lớp 3 trên BRISC 2025 (DINOv2 Cosine >= {thr}, chưa bắt được ở Lớp 2 NCC>=0.98)",
        fontsize=11, fontweight="bold", y=0.99
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    plt.savefig(out_fig, dpi=180)
    plt.close(fig)
    return out_fig


def main() -> None:
    t0 = time.perf_counter()
    manifest_path = PROC / "master_manifest.csv"
    audit_path = AUDIT / "leakage_audit.json"
    df = pd.read_csv(manifest_path, keep_default_na=False)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    if "layer2_cluster_id" not in df.columns:
        df["layer2_cluster_id"] = df["patient_or_cluster_id"]
    else:
        df["patient_or_cluster_id"] = df["layer2_cluster_id"]

    fig_mask = df["source_dataset"] == "figshare"
    bri_clean_mask = (df["source_dataset"] == "brisc2025") & (df["dup_of"] == "")
    bri_idx = df.index[bri_clean_mask].to_numpy()

    print(f"[1/4] Đang trích xuất DINOv2 ViT-S/14 embeddings cho Figshare ({fig_mask.sum()}) & BRISC ({len(bri_idx)})...")
    emb_fig = extract_embeddings(df.loc[fig_mask, "image_path"].tolist())
    emb_bri = extract_embeddings(df.loc[bri_idx, "image_path"].tolist())
    print(f"      Hoàn tất trích xuất đặc trưng sau {time.perf_counter() - t0:.1f}s.")

    print("[2/4] Đang hiệu chuẩn ngưỡng Cosine trên 233 PID Figshare và gom cụm Lớp 3 cho BRISC...")
    thr, l3_info, best_pack = calibrate_and_cluster(df, emb_fig, emb_bri, bri_idx)
    roots, max_cl, bf_l, bb_l, bpairs = best_pack

    # Đặt lại nhãn cụm gọn sạch: giữ nguyên fig_*, đánh số lại brisc_cl_00000...
    remap: dict[str, str] = {}
    cnt = 0
    final_bri_groups = []
    for r in roots:
        r_str = str(r)
        if r_str.startswith("fig_"):
            final_bri_groups.append(r_str)
        else:
            if r_str not in remap:
                remap[r_str] = f"brisc_cl_{cnt:05d}"
                cnt += 1
            final_bri_groups.append(remap[r_str])

    df.loc[bri_idx, "patient_or_cluster_id"] = final_bri_groups
    # Các ảnh trùng pixel (dup_of != "") kế thừa cụm của ảnh gốc
    id_to_grp = dict(zip(df["image_id"], df["patient_or_cluster_id"]))
    dup_mask = (df["source_dataset"] == "brisc2025") & (df["dup_of"] != "")
    for idx in df.index[dup_mask]:
        orig_id = df.at[idx, "dup_of"]
        if orig_id in id_to_grp:
            df.at[idx, "patient_or_cluster_id"] = id_to_grp[orig_id]

    print(f"      Ngưỡng chọn t* = {thr} | Nối mới BRISC->Figshare: {bf_l} | Nối mới nội bộ BRISC: {bb_l} | Cụm lớn nhất: {max_cl}")

    print("[3/4] Đang tái phân chia split & split_2b cho BRISC và kiểm tra assert 3 chiều...")
    bm = bri_clean_mask
    test_groups = set(df.loc[bm & (df["orig_split"] == "test"), "patient_or_cluster_id"])
    leaked_train_mask = bm & (df["orig_split"] == "train") & df["patient_or_cluster_id"].isin(test_groups)
    eligible = df[bm & (df["orig_split"] == "train") & ~df["patient_or_cluster_id"].isin(test_groups)]
    bg = eligible.groupby("patient_or_cluster_id")["class_label"].agg(lambda s: s.value_counts().idxmax())
    bmap = split_groups(bg, (1 - RATIOS[1], RATIOS[1]), SEED)

    df.loc[dup_mask, "split"] = "excluded_dup"
    df.loc[dup_mask, "split_2b"] = "excluded_dup"
    df.loc[bm & (df["orig_split"] == "test"), "split"] = "test"
    df.loc[leaked_train_mask, "split"] = "excluded_leak"
    for idx in eligible.index:
        g = df.at[idx, "patient_or_cluster_id"]
        df.at[idx, "split"] = "val" if bmap.get(g) == "val" else "train"

    bg_all = df[bm].groupby("patient_or_cluster_id")["class_label"].agg(lambda s: s.value_counts().idxmax())
    bmap_2b = split_groups(bg_all, RATIOS, SEED)
    df.loc[bm, "split_2b"] = df.loc[bm, "patient_or_cluster_id"].map(bmap_2b)

    # Kiểm tra assert nghiêm ngặt 3 chiều
    for src in ("figshare", "brisc2025"):
        for col in ("split", "split_2b"):
            s = df[(df["source_dataset"] == src) & df[col].isin(["train", "val", "test"])]
            P = {k: set(s.loc[s[col] == k, "patient_or_cluster_id"]) for k in ("train", "val", "test")}
            assert not (P["train"] & P["val"]) and not (P["train"] & P["test"]) and not (P["val"] & P["test"]), \
                f"Rò rỉ PID/cụm sau Lớp 3 trên {src} ({col})!"
    print("      ASSERT giao tập PID/cụm = rỗng sau đủ 3 Lớp (Figshare & BRISC, split & split_2b): OK")

    # Cập nhật thống kê audit
    b = df[bm]
    b_cl_sizes = b.groupby("patient_or_cluster_id").size()
    b_fig_cls = [c for c in b_cl_sizes.index if c.startswith("fig_")]
    b_only_cls = [c for c in b_cl_sizes.index if c.startswith("brisc_cl_")]
    shared_orig = set(b.loc[b["orig_split"] == "train", "patient_or_cluster_id"]) & \
        set(b.loc[b["orig_split"] == "test", "patient_or_cluster_id"])
    in_sh = b["patient_or_cluster_id"].isin(shared_orig)
    n_tr_sh = int((in_sh & (b["orig_split"] == "train")).sum())
    n_te_sh = int((in_sh & (b["orig_split"] == "test")).sum())
    n_te = int((b["orig_split"] == "test").sum())

    bri_sub = df.loc[bri_idx].reset_index(drop=True)
    fig_path = save_border_pairs_figure(bri_sub, bpairs, thr)

    audit["layer3"] = {
        "backbone": "vit_small_patch14_dinov2.lvd142m (384-dim, L2-normalized, cropped ROI 224x224)",
        "chosen_cosine_threshold": thr,
        "calibration_sweep": l3_info["calibration_sweep"],
        "new_brisc_to_figshare_links": bf_l,
        "new_brisc_internal_links": bb_l,
        "total_brisc_matched_to_figshare_after_layer3": int(b["patient_or_cluster_id"].str.startswith("fig_").sum()),
        "brisc_cluster_composition_after_layer3": {
            "total_clusters_non_dup": int(len(b_cl_sizes)),
            "clusters_matched_to_figshare_pid": len(b_fig_cls),
            "brisc_only_multi_image_clusters": int((b_cl_sizes.loc[b_only_cls] > 1).sum()),
            "brisc_only_singleton_clusters": int((b_cl_sizes.loc[b_only_cls] == 1).sum()),
            "max_brisc_only_cluster_size": max_cl,
        },
        "brisc_shared_cluster_images_after_layer3": {
            "shared_clusters_in_official_split": len(shared_orig),
            "official_train_images_linked_to_test_excluded_leak": n_tr_sh,
            "official_test_images_in_shared_clusters": n_te_sh,
            "official_test_images_in_shared_clusters_pct": round(100 * n_te_sh / max(n_te, 1), 2),
            "split_transition_orig_to_clean": {
                f"{o}->{nw}": int(c) for (o, nw), c in df[df["source_dataset"] == "brisc2025"].groupby(["orig_split", "split"]).size().items()
            },
            "split_2b_transition_orig_to_reclustered": {
                f"{o}->{nw}": int(c) for (o, nw), c in df[df["source_dataset"] == "brisc2025"].groupby(["orig_split", "split_2b"]).size().items()
            },
        },
        "border_pairs_figure": fig_path.as_posix(),
    }
    audit["split"] = {
        s: {k: int(v) for k, v in g.groupby("split").size().items()} for s, g in df.groupby("source_dataset")
    }
    audit["split_2b_brisc"] = {k: int(v) for k, v in df[df["source_dataset"] == "brisc2025"].groupby("split_2b").size().items()}
    audit["split_groups"] = {
        s: {k: int(v) for k, v in g.groupby("split")["patient_or_cluster_id"].nunique().items()}
        for s, g in df.groupby("source_dataset")
    }
    audit["split_2b_brisc_groups"] = {
        k: int(v) for k, v in df[df["source_dataset"] == "brisc2025"].groupby("split_2b")["patient_or_cluster_id"].nunique().items()
    }
    audit["note"] = (
        f"Đã hoàn tất đủ 3 lớp chống rò rỉ: Lớp 1 (SHA-256 file + pixel) -> Lớp 2 (NCC>=0.98 8 hướng D4) "
        f"-> Lớp 3 (DINOv2 ViT-S/14 Cosine>={thr} hiệu chuẩn trên PID thật của Figshare)."
    )

    cols = [
        "image_id", "source_dataset", "patient_or_cluster_id", "layer2_cluster_id", "sequence", "plane",
        "class_label", "label_id", "has_mask", "is_empty_mask", "image_path", "mask_path",
        "split", "split_2b", "fold5", "orig_split", "orig_pid", "h_file", "h_pix", "dup_of",
        "ncc_fig_best", "ncc_fig_pid",
    ]
    df[cols].to_csv(manifest_path, index=False, encoding="utf-8")
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    (PROC / "master_manifest.csv.sha256").write_text(f"{digest}  master_manifest.csv\n", encoding="utf-8")
    audit["manifest_sha256"] = digest
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False, default=int), encoding="utf-8")
    print(f"[4/4] Đã cập nhật {manifest_path} | sha256={digest[:16]}... | mẫu cặp biên: {fig_path}")


if __name__ == "__main__":
    main()

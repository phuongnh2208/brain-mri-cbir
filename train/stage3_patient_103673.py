"""Giai đoạn 3.1 — điều tra PID fig_103673 (đã sửa logic liên kết BRISC, không sửa nhãn)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data import verify_dedup_links as vdl  # noqa: E402

OUT = ROOT / "outputs/thesis_experiments/03_scientific_review"
PID = "fig_103673"
LABEL_MAP = {1: "meningioma", 2: "glioma", 3: "pituitary"}
NCC_THRESH = 0.98
DINOV2_THRESH = 0.965


def imread_safe(path: Path, flags=cv2.IMREAD_GRAYSCALE):
    arr = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(arr, flags)


def mat_info(n: str):
    cands = list((ROOT / "data/raw/figshare").rglob(f"{n}.mat"))
    if not cands:
        return None
    with h5py.File(cands[0], "r") as f:
        cj = f["cjdata"]
        lab = int(np.array(cj["label"]).squeeze())
        pid = "".join(chr(int(c)) for c in np.array(cj["PID"]).flatten())
        mask = np.array(cj["tumorMask"]).T > 0
    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    return dict(
        mat_file=cands[0].name,
        mat_label=lab,
        mat_label_name=LABEL_MAP[lab],
        mat_pid=pid.strip(),
        shape=f"{H}x{W}",
        mask_area_frac=round(float(mask.mean()), 5),
        centroid_y=round(float(ys.mean() / H), 3),
        centroid_x=round(float(xs.mean() / W), 3),
        bbox=f"y{ys.min()/H:.2f}-{ys.max()/H:.2f},x{xs.min()/W:.2f}-{xs.max()/W:.2f}",
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(ROOT / "data/processed/master_manifest.csv", keep_default_na=False)
    fig = man[man.source_dataset == "figshare"].copy()
    sub = fig[fig.patient_or_cluster_id == PID].copy()

    preds = {
        k: pd.read_csv(ROOT / f"outputs/thesis_experiments/02_classification/predictions/{k}_test.csv").set_index("image_id")
        for k in ("resnet50", "convnext_tiny", "swin_tiny")
    }
    rows = []
    for _, r in sub.iterrows():
        n = r.image_id.split("_")[1]
        d = dict(image_id=r.image_id, manifest_class=r.class_label, manifest_label_id=r.label_id, split=r.split, plane=r.plane)
        d.update(mat_info(n) or {})
        for k, p in preds.items():
            q = p.loc[r.image_id]
            d[f"{k}_pred"] = q.predicted_label
            d[f"{k}_p"] = f"{q.p_glioma:.3f}/{q.p_meningioma:.3f}/{q.p_pituitary:.3f}"
        rows.append(d)
    t = pd.DataFrame(rows).sort_values("image_id", key=lambda s: s.str.split("_").str[1].astype(int))
    t.to_csv(OUT / "patient_103673_slices.csv", index=False)

    # Hình học mask (đọc từ file đã tính nếu có, tránh chạy lại không cần thiết)
    geo_csv = OUT / "figshare_mask_geometry.csv"
    if geo_csv.exists():
        ref = pd.read_csv(geo_csv)
    else:
        ref_rows = []
        for _, r in fig.iterrows():
            m = imread_safe(ROOT / r.mask_path)
            if m is None:
                continue
            m = m > 127
            ys, xs = np.nonzero(m)
            if len(ys) == 0:
                continue
            ref_rows.append(dict(pid=r.patient_or_cluster_id, cls=r.class_label, split=r.split,
                                 area=m.mean(), cy=ys.mean() / m.shape[0], cx=xs.mean() / m.shape[1]))
        ref = pd.DataFrame(ref_rows)
        ref.to_csv(geo_csv, index=False)
    pid_geo = ref.groupby(["pid", "cls"])[["area", "cy", "cx"]].mean().reset_index()
    target = pid_geo[pid_geo.pid == PID].iloc[0]
    others = pid_geo[pid_geo.pid != PID].copy()
    others["dist"] = np.hypot(others.cy - target.cy, others.cx - target.cx)
    nn = others.nsmallest(10, "dist")

    # ---- Phân tích chuẩn xác liên kết BRISC -> fig_103673 (A..F, không cộng trùng) ----
    br = man[man.source_dataset == "brisc2025"].copy()
    br["ncc_val"] = pd.to_numeric(br["ncc_fig_best"], errors="coerce").fillna(-1.0)
    ncc_map = pd.read_csv(ROOT / "outputs/thesis_experiments/01_dataset_audit/tables/07_brisc_figshare_ncc_mapping.csv").set_index("brisc_image_id")

    cand_mask = (br.ncc_fig_pid == PID) | (br.patient_or_cluster_id == PID) | (br.layer2_cluster_id == PID)
    cand_ids = set(br.loc[cand_mask, "image_id"])
    # Bao gồm cả ảnh bị loại trùng pixel nếu dup_of trỏ vào bất kỳ ảnh nào trong cand_ids
    dup_mask = br.dup_of.isin(cand_ids)
    br_sub = br[cand_mask | dup_mask].copy().sort_values("image_id").reset_index(drop=True)

    # Tính DINOv2 cosine similarity trực tiếp giữa br_sub và 18 lát fig_103673
    cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
    emb_fig_103673 = vdl.extract_dinov2_embeddings([ROOT / p for p in sub["image_path"]], cfg)
    emb_br_sub = vdl.extract_dinov2_embeddings([ROOT / p for p in br_sub["image_path"]], cfg)
    sim = emb_br_sub @ emb_fig_103673.T
    best_cos = sim.max(axis=1)
    best_arg = sim.argmax(axis=1)
    fig_ids_103673 = sub["image_id"].values
    fig_cls_103673 = sub["class_label"].values

    verified_rows = []
    for i, r in br_sub.iterrows():
        iid = r["image_id"]
        ncc_val = float(r["ncc_val"])
        is_dup = (r["split"] == "excluded_dup") or (str(r["dup_of"]).strip() != "")
        in_A = (r["ncc_fig_pid"] == PID)
        in_B = in_A and (ncc_val >= NCC_THRESH)
        in_C = (r["patient_or_cluster_id"] == PID) and (not is_dup)
        cos_val = float(best_cos[i])
        best_fid = str(fig_ids_103673[int(best_arg[i])])
        same_cls = (r["class_label"] == fig_cls_103673[int(best_arg[i])])
        in_D_all = (not is_dup) and same_cls and (cos_val >= DINOV2_THRESH)
        # Phân loại nguồn gốc liên kết rời nhau (disjoint) cho từng ảnh:
        if is_dup:
            origin = "F_excluded_pixel_dup"
        elif in_B and in_C:
            origin = "L2_direct_NCC_ge_098" + ("_and_DINOv2_ge_0965" if in_D_all else "")
        elif in_C and (not in_B) and in_D_all:
            origin = "L3_direct_DINOv2_ge_0965_only"
        elif in_C and (not in_B) and (not in_D_all):
            origin = "L3_indirect_cluster_bridge"
        elif (not in_C) and in_A:
            origin = "unlinked_top1_NCC_below_098"
        else:
            origin = "other"

        nm = ncc_map.loc[iid] if iid in ncc_map.index else None
        verified_rows.append(dict(
            image_id=iid,
            class_label=r["class_label"],
            plane=r["plane"],
            split=r["split"],
            split_2b=r["split_2b"],
            ncc_fig_pid=r["ncc_fig_pid"],
            ncc_fig_best=round(ncc_val, 6),
            matched_figshare_image_id=str(nm["matched_figshare_image_id"]) if nm is not None else "",
            best_transformation=str(nm["best_transformation"]) if nm is not None else "",
            ncc_ge_098=bool(in_B),
            layer2_cluster_id=r["layer2_cluster_id"],
            patient_or_cluster_id=r["patient_or_cluster_id"],
            dinov2_cos_best_103673=round(cos_val, 6),
            dinov2_best_fig_id=best_fid,
            dinov2_direct_ge_0965=bool(in_D_all),
            is_pixel_dup=bool(is_dup),
            dup_of=r["dup_of"],
            link_origin=origin,
        ))
    vdf = pd.DataFrame(verified_rows)
    vdf.to_csv(OUT / "patient_103673_verified.csv", index=False)

    # Thống kê rõ từng tập A..F và phân rã rời nhau của tập C (36 ảnh hợp lệ)
    set_A = set(vdf[vdf.ncc_fig_pid == PID]["image_id"])
    set_B = set(vdf[vdf.ncc_ge_098]["image_id"])
    set_C = set(vdf[(vdf.patient_or_cluster_id == PID) & (~vdf.is_pixel_dup)]["image_id"])
    set_D_all = set(vdf[vdf.dinov2_direct_ge_0965 & (vdf.patient_or_cluster_id == PID)]["image_id"])
    set_D_new = set_D_all - set_B  # liên kết trực tiếp DINOv2 mới (không có NCC >= 0.98)
    set_E = set_C - set_B - set_D_all  # liên kết gián tiếp qua cụm (không NCC>=0.98, không DINOv2>=0.965 trực tiếp)
    set_F = set(vdf[vdf.is_pixel_dup]["image_id"])
    set_unlinked = set_A - set_C - set_F

    assert len(set_C) == len(set_B & set_C) + len(set_D_new) + len(set_E), "Disjoint partition of C mismatch!"

    link_summary = {
        "A_all_ncc_fig_pid_eq_103673": len(set_A),
        "B_ncc_fig_pid_eq_103673_and_ncc_ge_098": len(set_B),
        "C_patient_or_cluster_id_eq_103673_after_L3_non_dup": len(set_C),
        "D_direct_dinov2_cos_ge_0965_all_in_C": len(set_D_all),
        "D_direct_dinov2_cos_ge_0965_with_ncc_lt_098_new_in_L3": len(set_D_new),
        "E_indirect_cluster_bridge_in_C": len(set_E),
        "F_excluded_pixel_dup": len(set_F),
        "A_minus_C_unlinked_below_threshold": len(set_unlinked),
        "disjoint_partition_of_C": {
            "L2_direct_NCC_ge_098": len(set_B & set_C),
            "L3_direct_DINOv2_only": len(set_D_new),
            "L3_indirect_cluster_bridge": len(set_E),
            "sum_check": len(set_B & set_C) + len(set_D_new) + len(set_E),
        },
        "class_label_counts_in_B": vdf[vdf.ncc_ge_098]["class_label"].value_counts().to_dict(),
        "class_label_counts_in_C": vdf[vdf.image_id.isin(set_C)]["class_label"].value_counts().to_dict(),
        "origin_counts": vdf["link_origin"].value_counts().to_dict(),
    }

    res = dict(
        n_slices=len(sub),
        splits=sub.split.unique().tolist(),
        manifest_classes=sub.class_label.unique().tolist(),
        mat_labels=t["mat_label_name"].unique().tolist(),
        mat_pids=t["mat_pid"].unique().tolist(),
        target_geometry=target.to_dict(),
        nearest10_by_centroid=nn[["pid", "cls", "area", "cy", "cx", "dist"]].round(3).to_dict("records"),
        nearest10_class_counts=nn.cls.value_counts().to_dict(),
        brisc_link_summary=link_summary,
        in_3_mismatch_pairs=bool(PID in pd.read_csv(ROOT / "outputs/thesis_experiments/01_dataset_audit/tables/11_ncc_ge98_class_mismatch_3pairs.csv").figshare_pid.values),
    )
    (OUT / "patient_103673_evidence.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(link_summary, indent=2, ensure_ascii=False))
    print("\n--- Non-NCC>=0.98 rows ---")
    print(vdf[~vdf.ncc_ge_098][["image_id", "class_label", "plane", "ncc_fig_best", "dinov2_cos_best_103673", "patient_or_cluster_id", "link_origin"]].to_string())


if __name__ == "__main__":
    main()

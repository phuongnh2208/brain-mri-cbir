"""Giai đoạn 3 — điều tra PID fig_103673 (chỉ đọc, không sửa nhãn)."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/thesis_experiments/03_scientific_review"
PID = "fig_103673"
LABEL_MAP = {1: "meningioma", 2: "glioma", 3: "pituitary"}


def mat_info(n):
    cands = list((ROOT / "data/raw/figshare").rglob(f"{n}.mat"))
    if not cands:
        return None
    with h5py.File(cands[0], "r") as f:
        cj = f["cjdata"]
        lab = int(np.array(cj["label"]).squeeze())
        pid = "".join(chr(int(c)) for c in np.array(cj["PID"]).flatten())
        img = np.array(cj["image"]).T
        mask = np.array(cj["tumorMask"]).T > 0
    ys, xs = np.nonzero(mask)
    H, W = mask.shape
    return dict(mat_file=cands[0].name, mat_label=lab, mat_label_name=LABEL_MAP[lab], mat_pid=pid.strip(), shape=f"{H}x{W}",
                mask_area_frac=round(mask.mean(), 5), centroid_y=round(ys.mean() / H, 3), centroid_x=round(xs.mean() / W, 3),
                bbox=f"y{ys.min()/H:.2f}-{ys.max()/H:.2f},x{xs.min()/W:.2f}-{xs.max()/W:.2f}")


def main():
    man = pd.read_csv(ROOT / "data/processed/master_manifest.csv", keep_default_na=False)
    fig = man[man.source_dataset == "figshare"]
    sub = fig[fig.patient_or_cluster_id == PID].copy()
    preds = {k: pd.read_csv(ROOT / f"outputs/thesis_experiments/02_classification/predictions/{k}_test.csv").set_index("image_id")
             for k in ("resnet50", "convnext_tiny", "swin_tiny")}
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
    # So sánh vị trí/diện tích với các PID meningioma/pituitary khác (mọi split, từ PNG mask đã xử lý)
    import cv2
    ref = []
    for _, r in fig.iterrows():
        m = cv2.imread(r.mask_path, cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        m = m > 127
        ys, xs = np.nonzero(m)
        if len(ys) == 0:
            continue
        ref.append(dict(pid=r.patient_or_cluster_id, cls=r.class_label, split=r.split, area=m.mean(), cy=ys.mean() / m.shape[0], cx=xs.mean() / m.shape[1]))
    ref = pd.DataFrame(ref)
    ref.to_csv(OUT / "figshare_mask_geometry.csv", index=False)
    pid_geo = ref.groupby(["pid", "cls"])[["area", "cy", "cx"]].mean().reset_index()
    target = pid_geo[pid_geo.pid == PID].iloc[0]
    others = pid_geo[pid_geo.pid != PID]
    others = others.assign(dist=np.hypot(others.cy - target.cy, others.cx - target.cx))
    nn = others.nsmallest(10, "dist")
    cls_stats = ref.groupby("cls")[["area", "cy", "cx"]].describe(percentiles=[.25, .5, .75]).round(3)
    # Liên kết BRISC
    br = man[(man.source_dataset == "brisc2025") & (man.ncc_fig_pid == PID)]
    res = dict(
        n_slices=len(sub), splits=sub.split.unique().tolist(), manifest_classes=sub.class_label.unique().tolist(),
        mat_labels=t.get("mat_label_name", pd.Series()).unique().tolist(), mat_pids=t.get("mat_pid", pd.Series()).unique().tolist(),
        target_geometry=target.to_dict(), nearest10_by_centroid=nn[["pid", "cls", "area", "cy", "cx", "dist"]].round(3).to_dict("records"),
        nearest10_class_counts=nn.cls.value_counts().to_dict(),
        class_geometry=json.loads(cls_stats.to_json()),
        brisc_linked_n=len(br), brisc_linked=br[["image_id", "class_label", "plane", "split_2b", "ncc_fig_best"]].to_dict("records"),
        in_3_mismatch_pairs=bool(PID in pd.read_csv(ROOT / "outputs/thesis_experiments/01_dataset_audit/tables/11_ncc_ge98_class_mismatch_3pairs.csv").figshare_pid.values),
    )
    (OUT / "patient_103673_evidence.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(t.drop(columns=["split"]).to_string())
    print(json.dumps({k: v for k, v in res.items() if k != "class_geometry"}, indent=1, ensure_ascii=False, default=str))
    print(cls_stats.to_string())


if __name__ == "__main__":
    main()

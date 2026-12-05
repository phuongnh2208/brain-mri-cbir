"""Pipeline Tuần 2: Lớp 1 (SHA-256, PNG 8-bit) + Lớp 2 (NCC 8 hướng) toàn tập,
gom nhóm bệnh nhân, chia 70/15/15 theo nhóm và xuất master_manifest.csv.

Chạy từ thư mục gốc:  python -u data/build_manifest.py
Lưu ý: Lớp 3 (gom cụm embedding) chưa có -> cụm BRISC hiện chỉ dựa trên NCC.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).parent))
from check_figshare_mat import load_figshare_mat  # noqa: E402
import dedup_utils as du  # noqa: E402

CFG = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))
PATHS = CFG["paths"]
PROC = Path(PATHS["processed_dir"])
AUDIT = Path(PATHS["outputs_dir"]) / "audit"
SEED = CFG["project"]["seeds"][0]
THR = CFG["split"]["dedup"]["ncc_threshold"]
RATIOS = (CFG["split"]["ratios"]["train"], CFG["split"]["ratios"]["val"])
FIG_LABEL = CFG["labels"]["figshare_raw_to_name"]
FORCE = "--force" in sys.argv      # mặc định bỏ qua PNG đã có để chạy lại nhanh
CLASS_ID = {c: i for i, c in enumerate(CFG["labels"]["class_names_4"])}
T0 = time.perf_counter()


def log(msg: str) -> None:
    print(f"[{time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def rel(p: Path) -> str:
    return Path(p).as_posix()


def save_pair(src: str, image_id: str, u8: np.ndarray, mask: np.ndarray | None) -> tuple[str, str]:
    ip = PROC / "images" / src / f"{image_id}.png"
    if FORCE or not ip.exists():
        du.save_png8(u8, ip)
    mp = ""
    if mask is not None:
        m = PROC / "masks" / src / f"{image_id}.png"
        if FORCE or not m.exists():
            du.save_png8((mask > 0).astype(np.uint8) * 255, m)
        mp = rel(m)
    return rel(ip), mp


# ------------------------------------------------------------------ nạp 3 nguồn (Lớp 1)
def load_figshare() -> tuple[list[dict], list[np.ndarray]]:
    rows, vecs = [], []
    mats = sorted(Path(PATHS["figshare"]).rglob("*.mat"), key=lambda p: (len(p.stem), p.stem))
    for p in mats:
        it = load_figshare_mat(p)
        u8 = du.to_uint8_p1_p99(it["image"])
        iid = f"figshare_{p.stem}"
        ip, mp = save_pair("figshare", iid, u8, it["mask"])
        rows.append(dict(
            image_id=iid, source_dataset="figshare", orig_pid=f"fig_{it['pid']}", sequence="T1-CE", plane="unknown",
            class_label=FIG_LABEL[it["label"]], has_mask=True, is_empty_mask=bool(it["mask"].max() == 0),
            image_path=ip, mask_path=mp, orig_split="",
            h_file=du.sha256_file(p), h_pix=du.sha256_pixels(du.crop_black_border(u8)),
        ))
        vecs.append(du.ncc_vector(u8).ravel())
    return rows, vecs


def load_brisc() -> tuple[list[dict], list[np.ndarray], int]:
    root = Path(PATHS["brisc2025"])
    man = pd.read_csv(root / "manifest.csv")
    man = man[(man["task"] == "classification") & (man["is_mask"].astype(str).str.lower() == "false")]
    rows, vecs, bad_sha = [], [], 0
    for r in man.itertuples():
        p = root / r.relative_path.replace("\\", "/")
        if du.sha256_file(p) != r.sha256:
            bad_sha += 1
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        u8 = du.to_uint8_p1_p99(img)
        mpath = root / "segmentation_task" / r.split / "masks" / f"{Path(r.filename).stem}.png"
        mask = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE) if mpath.exists() else None
        if mask is not None:
            assert mask.shape == u8.shape, f"Lệch kích thước mask {r.filename}"
        iid = Path(r.filename).stem
        ip, mp = save_pair("brisc2025", iid, u8, mask)
        rows.append(dict(
            image_id=iid, source_dataset="brisc2025", orig_pid="", sequence=r.sequence, plane=r.plane_label,
            class_label=r.tumor_label, has_mask=mask is not None,
            is_empty_mask=(mask is None) or bool(mask.max() == 0),
            image_path=ip, mask_path=mp, orig_split=r.split,
            h_file=r.sha256, h_pix=du.sha256_pixels(du.crop_black_border(u8)),
        ))
        vecs.append(du.ncc_vector(u8).ravel())
    return rows, vecs, bad_sha


def load_lgg() -> list[dict]:
    rows = []
    root = Path(PATHS["lgg_flair"])
    for pdir in sorted(d for d in root.iterdir() if d.is_dir()):
        for tif in sorted(p for p in pdir.glob("*.tif") if not p.name.endswith("_mask.tif")):
            img = np.array(Image.open(tif))
            img = img[..., 1] if img.ndim == 3 else img          # kênh 1 = FLAIR
            mask = np.array(Image.open(tif.with_name(tif.stem + "_mask.tif")))
            if mask.ndim == 3:
                mask = mask[..., 0]
            u8 = du.to_uint8_p1_p99(img)
            iid = f"lgg_{tif.stem}"
            ip, mp = save_pair("lgg_flair", iid, u8, mask)
            rows.append(dict(
                image_id=iid, source_dataset="lgg_flair", orig_pid=pdir.name, sequence="FLAIR", plane="axial",
                class_label="glioma", has_mask=True, is_empty_mask=bool(mask.max() == 0),
                image_path=ip, mask_path=mp, orig_split="",
                h_file=du.sha256_file(tif), h_pix=du.sha256_pixels(du.crop_black_border(u8)),
            ))
    return rows


# ------------------------------------------------------------------ gom nhóm
class UF:
    def __init__(self) -> None:
        self.p: dict = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def split_groups(glabel: pd.Series, ratios: tuple[float, float], seed: int) -> dict[str, str]:
    """Chia nhóm phân tầng theo nhãn đa số của nhóm; ratios=(train, val), phần còn lại là test."""
    rng, out = random.Random(seed), {}
    for cls in sorted(glabel.unique()):
        g = sorted(glabel.index[glabel == cls])
        rng.shuffle(g)
        n = len(g)
        ntr, nva = round(n * ratios[0]), round(n * ratios[1])
        for i, grp in enumerate(g):
            out[grp] = "train" if i < ntr else ("val" if i < ntr + nva else "test")
    return out


def main() -> None:
    AUDIT.mkdir(parents=True, exist_ok=True)
    # ---------------- Lớp 1
    fig_rows, fig_vecs = load_figshare()
    log(f"Figshare: {len(fig_rows)} ảnh")
    bri_rows, bri_vecs, bad_sha = load_brisc()
    log(f"BRISC: {len(bri_rows)} ảnh | sai SHA so với manifest gốc: {bad_sha}")
    lgg_rows = load_lgg()
    log(f"LGG-FLAIR: {len(lgg_rows)} ảnh")
    nf, nb = len(fig_rows), len(bri_rows)
    df = pd.DataFrame(fig_rows + bri_rows + lgg_rows)
    df["label_id"] = df["class_label"].map(CLASS_ID)
    assert df["label_id"].notna().all(), "Nhãn không có trong labels.class_names_4"
    df["label_id"] = df["label_id"].astype(int)

    df["dup_of"] = ""
    first: dict = {}
    for i, (src, h) in enumerate(zip(df["source_dataset"], df["h_pix"])):
        if (src, h) in first:
            df.at[i, "dup_of"] = df.at[first[(src, h)], "image_id"]
        else:
            first[(src, h)] = i
    cross = df.groupby("h_pix")["source_dataset"].nunique()
    audit = {"layer1": {
        "counts": df["source_dataset"].value_counts().to_dict(),
        "brisc_sha_mismatch": bad_sha,
        "unique_h_file": {s: int(g["h_file"].nunique()) for s, g in df.groupby("source_dataset")},
        "unique_h_pix": {s: int(g["h_pix"].nunique()) for s, g in df.groupby("source_dataset")},
        "exact_pixel_dups_within_source": df[df["dup_of"] != ""].groupby("source_dataset").size().to_dict(),
        "pixel_hash_shared_across_sources": int((cross > 1).sum()),
    }}
    log(f"Lớp 1 xong: {audit['layer1']['exact_pixel_dups_within_source']} trùng pixel trong nguồn; "
        f"{audit['layer1']['pixel_hash_shared_across_sources']} hash dùng chung giữa các nguồn")

    # ---------------- Lớp 2
    fv, bv = np.stack(fig_vecs), np.stack(bri_vecs)
    del fig_vecs, bri_vecs
    ncc_fb = du.ncc_cross_best(bv, fv)                       # BRISC x Figshare
    log("NCC BRISC x Figshare xong")
    best_fb, arg_fb = ncc_fb.max(1), ncc_fb.argmax(1)
    del ncc_fb
    ncc_ff = du.ncc_cross_best(fv, fv)
    np.fill_diagonal(ncc_ff, -1)
    log("NCC Figshare x Figshare xong")
    ncc_bb = du.ncc_cross_best(bv, bv)
    np.fill_diagonal(ncc_bb, -1)
    log("NCC BRISC x BRISC xong")
    del fv, bv

    fig_pid = df["orig_pid"].values[:nf]
    df["ncc_fig_best"] = np.nan
    df["ncc_fig_pid"] = ""
    df.loc[nf:nf + nb - 1, "ncc_fig_best"] = best_fb
    df.loc[nf:nf + nb - 1, "ncc_fig_pid"] = [fig_pid[j] for j in arg_fb]

    uf = UF()
    ff = np.argwhere(np.triu(ncc_ff >= THR, 1))
    for i, j in ff:
        uf.union(("p", fig_pid[i]), ("p", fig_pid[j]))
    bb = np.argwhere(np.triu(ncc_bb >= THR, 1))
    for i, j in bb:
        uf.union(("b", int(i)), ("b", int(j)))
    for i in range(nb):
        if best_fb[i] >= THR:
            uf.union(("b", i), ("p", fig_pid[arg_fb[i]]))
    for pid in set(fig_pid):
        uf.find(("p", pid))

    comp_pids: dict = {}
    for node in list(uf.p):
        if node[0] == "p":
            comp_pids.setdefault(uf.find(node), []).append(node[1])
    label_of: dict = {}
    n_cl = 0

    def comp_label(root):
        nonlocal n_cl
        if root not in label_of:
            if root in comp_pids:
                label_of[root] = min(comp_pids[root])
            else:
                label_of[root] = f"brisc_cl_{n_cl:05d}"
                n_cl += 1
        return label_of[root]

    df["patient_or_cluster_id"] = ""
    df.loc[:nf - 1, "patient_or_cluster_id"] = [comp_label(uf.find(("p", p))) for p in fig_pid]
    df.loc[nf:nf + nb - 1, "patient_or_cluster_id"] = [comp_label(uf.find(("b", i))) for i in range(nb)]
    lg = df["source_dataset"] == "lgg_flair"
    df.loc[lg, "patient_or_cluster_id"] = df.loc[lg, "orig_pid"]

    orig_b = df.iloc[nf:nf + nb]
    cross_tt = sum(1 for i, j in bb if orig_b["orig_split"].iloc[i] != orig_b["orig_split"].iloc[j])
    same_cls = sum(1 for i, j in bb if orig_b["class_label"].iloc[i] == orig_b["class_label"].iloc[j])
    audit["layer2"] = {
        "threshold": THR,
        "brisc_vs_figshare": {
            f"matches_ncc>={t}": int((best_fb >= t).sum()) for t in (0.95, 0.98, 0.99)
        } | {
            "ncc_best_quantiles": {str(q): float(np.quantile(best_fb, q)) for q in (0.5, 0.9, 0.99, 1.0)},
            "matched_by_class": orig_b.loc[best_fb >= THR, "class_label"].value_counts().to_dict(),
            "distinct_figshare_pids_matched": int(len({fig_pid[arg_fb[i]] for i in range(nb) if best_fb[i] >= THR})),
        },
        "figshare_vs_figshare_pairs": int(len(ff)),
        "figshare_pairs_different_pid": int(sum(1 for i, j in ff if fig_pid[i] != fig_pid[j])),
        "brisc_vs_brisc_pairs": int(len(bb)),
        "brisc_pairs_crossing_official_train_test": int(cross_tt),
        "brisc_pairs_same_class": int(same_cls),
    }
    log(f"Lớp 2 xong: BRISC khớp Figshare {int((best_fb >= THR).sum())}/{nb}; "
        f"cặp BRISC gần trùng {len(bb)} (chéo train/test: {cross_tt})")

    # ---------------- chia tập
    df["split"] = ""
    df["split_2b"] = ""
    df["fold5"] = -1
    excl = (df["dup_of"] != "") & df["source_dataset"].isin(["figshare", "brisc2025"])
    df.loc[excl, "split"] = "excluded_dup"
    df.loc[excl, "split_2b"] = "excluded_dup"

    # Nhánh 1: Figshare — chia 70/15/15 nghiêm ngặt theo PID + 5-fold CV theo PID
    fm = (df["source_dataset"] == "figshare") & ~excl
    fg = df[fm].groupby("patient_or_cluster_id")["class_label"].agg(lambda s: s.value_counts().idxmax())
    fmap = split_groups(fg, RATIOS, SEED)
    df.loc[fm, "split"] = df.loc[fm, "patient_or_cluster_id"].map(fmap)
    df.loc[fm, "split_2b"] = df.loc[fm, "split"]
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    sub = df[fm]
    for k, (_, te) in enumerate(sgkf.split(sub, sub["class_label"], sub["patient_or_cluster_id"])):
        df.loc[sub.index[te], "fold5"] = k

    # Nhánh 2: BRISC 2025
    # - split (khử rò rỉ trên test chuẩn): giữ test chuẩn, gắn 'excluded_leak' cho ảnh train dính vào cụm của test,
    #   phần cụm train sạch còn lại chia train/val (85/15). Đảm bảo giao tập cụm train/val/test = rỗng.
    # - split_2b (tái chia toàn bộ theo cụm 70/15/15): giữ đủ mọi cụm không trùng pixel, chia mới theo cụm.
    bm = (df["source_dataset"] == "brisc2025") & ~excl
    test_groups = set(df.loc[bm & (df["orig_split"] == "test"), "patient_or_cluster_id"])
    leaked_train_mask = bm & (df["orig_split"] == "train") & df["patient_or_cluster_id"].isin(test_groups)
    eligible = df[bm & (df["orig_split"] == "train") & ~df["patient_or_cluster_id"].isin(test_groups)]
    bg = eligible.groupby("patient_or_cluster_id")["class_label"].agg(lambda s: s.value_counts().idxmax())
    bmap = split_groups(bg, (1 - RATIOS[1], RATIOS[1]), SEED)       # train/val 85/15 trên phần sạch

    df.loc[bm & (df["orig_split"] == "test"), "split"] = "test"
    df.loc[leaked_train_mask, "split"] = "excluded_leak"
    for idx in eligible.index:
        g = df.at[idx, "patient_or_cluster_id"]
        df.at[idx, "split"] = "val" if bmap.get(g) == "val" else "train"

    bg_all = df[bm].groupby("patient_or_cluster_id")["class_label"].agg(lambda s: s.value_counts().idxmax())
    bmap_2b = split_groups(bg_all, RATIOS, SEED)
    df.loc[bm, "split_2b"] = df.loc[bm, "patient_or_cluster_id"].map(bmap_2b)

    # Nhánh 3: LGG-FLAIR — khóa hoàn toàn làm tập kiểm chứng ngoại suy OOD
    df.loc[lg, "split"] = "ood_test"
    df.loc[lg, "split_2b"] = "ood_test"

    # ---------------- kiểm tra chống rò rỉ nghiêm ngặt (cả Figshare và BRISC)
    for src in ("figshare", "brisc2025"):
        for col in ("split", "split_2b"):
            s = df[(df["source_dataset"] == src) & df[col].isin(["train", "val", "test"])]
            P = {k: set(s.loc[s[col] == k, "patient_or_cluster_id"]) for k in ("train", "val", "test")}
            assert not (P["train"] & P["val"]) and not (P["train"] & P["test"]) and not (P["val"] & P["test"]), \
                f"Rò rỉ PID/cụm trên {src} ({col})!"
    log("ASSERT giao tập PID/cụm = rỗng cho cả Figshare và BRISC (split & split_2b): OK")

    # Thống kê chi tiết cụm BRISC và số ảnh bị chuyển trạng thái do nối cụm để giải trình M1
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

    audit["layer2"]["brisc_clusters_shared_train_test_official"] = len(shared_orig)
    audit["layer2"]["brisc_cluster_Composition"] = {
        "total_clusters_non_dup": int(len(b_cl_sizes)),
        "clusters_matched_to_figshare_pid": len(b_fig_cls),
        "brisc_only_multi_image_clusters": int((b_cl_sizes.loc[b_only_cls] > 1).sum()),
        "brisc_only_singleton_clusters": int((b_cl_sizes.loc[b_only_cls] == 1).sum()),
    }
    audit["layer2"]["brisc_shared_cluster_images"] = {
        "shared_clusters_in_official_split": len(shared_orig),
        "official_train_images_linked_to_test_excluded_leak": n_tr_sh,
        "official_test_images_in_shared_clusters": n_te_sh,
        "official_test_images_in_shared_clusters_pct": round(100 * n_te_sh / max(n_te, 1), 2),
        "split_transition_orig_to_clean": {
            f"{o}->{nw}": int(cnt) for (o, nw), cnt in df[df["source_dataset"] == "brisc2025"].groupby(["orig_split", "split"]).size().items()
        },
        "split_2b_transition_orig_to_reclustered": {
            f"{o}->{nw}": int(cnt) for (o, nw), cnt in df[df["source_dataset"] == "brisc2025"].groupby(["orig_split", "split_2b"]).size().items()
        },
    }
    log(f"BRISC (orig_split): {len(shared_orig)} cụm dính chéo train/test -> đã tách {n_tr_sh} ảnh train sang 'excluded_leak' "
        f"(cùng cụm với {n_te_sh}/{n_te} = {100 * n_te_sh / max(n_te, 1):.1f}% ảnh test); đồng thời tạo 'split_2b' chia lại 70/15/15 theo cụm")

    audit["split"] = {
        s: {k: int(v) for k, v in g.groupby("split").size().items()} for s, g in df.groupby("source_dataset")
    }
    audit["split_2b_brisc"] = {k: int(v) for k, v in df[df["source_dataset"] == "brisc2025"].groupby("split_2b").size().items()}
    audit["split_groups"] = {
        s: {k: int(v) for k, v in g.groupby("split")["patient_or_cluster_id"].nunique().items()}
        for s, g in df.groupby("source_dataset")
    }
    audit["split_class_figshare"] = df[df["source_dataset"] == "figshare"].groupby(["split", "class_label"]).size().unstack(fill_value=0).to_dict()
    audit["label_id_map"] = CLASS_ID
    audit["note"] = "Lớp 3 (embedding clustering) chưa chạy: cụm BRISC hiện dựa trên SHA-256 + NCC>=0.98 và truy vết PID Figshare."

    # Lưu ý: h_pix là hash của ảnh ĐÃ CẮT VIỀN ĐEN (crop_black_border), không phải hash file PNG trong data/processed/
    # (PNG lưu giữ nguyên khung gốc để khớp mask). Muốn kiểm tra lại từ PNG phải cắt viền bằng cùng hàm trước khi băm.
    audit["note_h_pix"] = "h_pix = SHA-256 của ảnh uint8 đã cắt viền đen (crop_black_border); PNG lưu giữ nguyên khung gốc."
    cols = ["image_id", "source_dataset", "patient_or_cluster_id", "sequence", "plane", "class_label", "label_id", "has_mask",
            "is_empty_mask", "image_path", "mask_path", "split", "split_2b", "fold5", "orig_split", "orig_pid", "h_file", "h_pix",
            "dup_of", "ncc_fig_best", "ncc_fig_pid"]
    out = PROC / "master_manifest.csv"
    df[cols].to_csv(out, index=False, encoding="utf-8")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (PROC / "master_manifest.csv.sha256").write_text(f"{digest}  master_manifest.csv\n", encoding="utf-8")
    audit["manifest_sha256"] = digest
    audit["seed"] = SEED
    (AUDIT / "leakage_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False, default=int), encoding="utf-8")
    log(f"Đã ghi {out} ({len(df)} dòng) | sha256={digest[:16]}... | audit: {AUDIT / 'leakage_audit.json'}")


if __name__ == "__main__":
    main()

from pathlib import Path
from collections import Counter
import h5py
import numpy as np
import scipy.io
from PIL import Image

FIGSHARE_LABEL = {1: "meningioma", 2: "glioma", 3: "pituitary"}


def inspect_figshare(root: Path) -> None:
    mats = sorted(root.rglob("*.mat"))
    print(f"\n=== 1. FIGSHARE ({root}) ===")
    if not mats:
        print("Chưa tìm thấy tệp .mat nào.")
        return

    labels, pids, shapes = Counter(), set(), Counter()
    for p in mats:
        try:
            with h5py.File(p, "r") as f:
                cj = f["cjdata"]
                lbl = int(np.array(cj["label"]).squeeze())
                pid_raw = np.array(cj["PID"]).squeeze()
                pid = "".join(chr(int(c)) for c in pid_raw.flatten()) if pid_raw.ndim > 0 else str(int(pid_raw))
                shp = tuple(np.array(cj["image"]).T.shape)
        except OSError:
            cj = scipy.io.loadmat(p)["cjdata"][0, 0]
            lbl = int(np.array(cj["label"]).squeeze())
            pid = str(np.array(cj["PID"]).squeeze())
            shp = tuple(np.array(cj["image"]).T.shape)

        labels[FIGSHARE_LABEL.get(lbl, str(lbl))] += 1
        pids.add(pid.strip())
        shapes[shp] += 1

    print(f"- Tổng số lát cắt: {len(mats)} | Số bệnh nhân (PID) duy nhất: {len(pids)}")
    print(f"- Phân bố lớp: {dict(labels)}")
    print(f"- Kích thước gốc: {dict(shapes)}")


def inspect_brisc(root: Path) -> None:
    print(f"\n=== 2. BRISC 2025 ({root}) ===")
    cls_dir = root / "classification_task"
    seg_dir = root / "segmentation_task"
    if not cls_dir.exists():
        print("Chưa tìm thấy thư mục classification_task trong brisc2025.")
        return

    for split in ["train", "test"]:
        split_dir = cls_dir / split
        if not split_dir.exists():
            continue
        counts = {d.name: len(list(d.glob("*.*"))) for d in sorted(split_dir.iterdir()) if d.is_dir()}
        print(f"- Classification [{split}]: tổng {sum(counts.values())} ảnh | {counts}")

    if seg_dir.exists():
        for split in ["train", "test"]:
            img_dir = seg_dir / split / "images"
            msk_dir = seg_dir / split / "masks"
            if img_dir.exists():
                print(f"- Segmentation   [{split}]: {len(list(img_dir.glob('*.*')))} ảnh | {len(list(msk_dir.glob('*.*')))} masks")


def inspect_lgg(root: Path) -> None:
    print(f"\n=== 3. LGG-FLAIR ({root}) ===")
    if not root.exists():
        print("Chưa tải thư mục lgg_flair.")
        return

    all_tifs = list(root.rglob("*.tif"))
    masks = [p for p in all_tifs if p.name.endswith("_mask.tif")]
    imgs = [p for p in all_tifs if not p.name.endswith("_mask.tif")]
    patient_dirs = {p.parent.name for p in imgs}

    pos_slices = 0
    for m in masks:
        if np.array(Image.open(m)).max() > 0:
            pos_slices += 1

    print(f"- Số thư mục bệnh nhân: {len(patient_dirs)} | Tổng lát cắt: {len(imgs)} | Tổng masks: {len(masks)}")
    print(f"- Lát cắt có u (mask > 0): {pos_slices} | Lát cắt trống (không u): {len(masks) - pos_slices}")


def main() -> None:
    inspect_figshare(Path("data/raw/figshare"))
    inspect_brisc(Path("data/raw/brisc2025"))
    inspect_lgg(Path("data/raw/lgg_flair"))


if __name__ == "__main__":
    main()
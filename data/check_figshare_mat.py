from pathlib import Path
import random
import h5py
import numpy as np
import scipy.io
import matplotlib.pyplot as plt

LABEL_MAP = {1: "meningioma", 2: "glioma", 3: "pituitary"}


def load_figshare_mat(mat_path: Path) -> dict[str, object]:
    """Đọc tệp .mat Figshare (ưu tiên h5py v7.3, fallback scipy) và chuyển vị .T."""
    try:
        with h5py.File(mat_path, "r") as f:
            cj = f["cjdata"]
            image = np.array(cj["image"]).T
            mask = np.array(cj["tumorMask"]).T
            label = int(np.array(cj["label"]).squeeze())
            pid_raw = np.array(cj["PID"]).squeeze()
            pid = "".join(chr(int(c)) for c in pid_raw.flatten()) if pid_raw.ndim > 0 else str(int(pid_raw))
    except OSError:
        mat = scipy.io.loadmat(mat_path)
        cj = mat["cjdata"][0, 0]
        image = np.array(cj["image"]).T
        mask = np.array(cj["tumorMask"]).T
        label = int(np.array(cj["label"]).squeeze())
        pid = str(np.array(cj["PID"]).squeeze())

    assert image.shape == mask.shape, f"Lệch kích thước tại {mat_path}: {image.shape} vs {mask.shape}"
    return {"image": image, "mask": (mask > 0).astype(np.uint8), "label": label, "pid": pid.strip()}


def normalize_p1_p99(img: np.ndarray) -> np.ndarray:
    """Cắt phân vị 1-99% và đưa về uint8 [0, 255] để hiển thị."""
    img_f = img.astype(np.float32)
    p1, p99 = np.percentile(img_f, (1, 99))
    img_clip = np.clip(img_f, p1, p99)
    norm = (img_clip - p1) / (p99 - p1 + 1e-8)
    return (norm * 255).astype(np.uint8)


def main() -> None:
    raw_dir = Path("data/raw/figshare")
    mat_files = sorted(raw_dir.rglob("*.mat"))
    assert len(mat_files) > 0, f"Không tìm thấy file .mat nào trong {raw_dir}"
    print(f"Tìm thấy {len(mat_files)} tệp .mat trong {raw_dir}")

    random.seed(42)
    samples = random.sample(mat_files, min(10, len(mat_files)))

    fig, axes = plt.subplots(2, 5, figsize=(18, 7))
    for ax, path in zip(axes.flat, samples):
        item = load_figshare_mat(path)
        img_u8 = normalize_p1_p99(item["image"])
        mask = item["mask"]
        ax.imshow(img_u8, cmap="gray")
        ax.imshow(np.ma.masked_where(mask == 0, mask), cmap="autumn", alpha=0.45)
        ax.set_title(f"{path.name} | PID:{item['pid']}\n{LABEL_MAP.get(item['label'], '?')} | {img_u8.shape}", fontsize=9)
        ax.axis("off")

    out_path = Path("outputs/figshare_check_10.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Đã lưu ảnh kiểm tra tại: {out_path}")


if __name__ == "__main__":
    main()
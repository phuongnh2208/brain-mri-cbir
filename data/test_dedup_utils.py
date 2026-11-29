"""Chạy thử dedup_utils trên 100 ảnh mẫu Figshare (+ bản sao giả để kiểm tra bắt trùng)."""
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from check_figshare_mat import load_figshare_mat  # noqa: E402
import dedup_utils as du  # noqa: E402

N = 100
OUT = Path("outputs/dedup_sample")


def main() -> None:
    mats = sorted(Path("data/raw/figshare").rglob("*.mat"))
    assert mats, "Không thấy .mat"
    random.seed(42)
    sample = random.sample(mats, N)

    # ---- Lớp 1
    t0 = time.perf_counter()
    items = []
    for p in sample:
        it = load_figshare_mat(p)
        raw = it["image"]
        cropped = du.crop_black_border(raw)
        u8 = du.to_uint8_p1_p99(cropped)
        items.append({
            "name": p.stem, "pid": it["pid"], "u8": u8,
            "h_file": du.sha256_file(p), "h_pix": du.sha256_pixels(u8),
        })
        du.save_png8(u8, OUT / f"{p.stem}.png")
    t1 = time.perf_counter() - t0
    print(f"[Lớp 1] {N} ảnh: {t1:.2f}s ({t1 / N * 1000:.1f} ms/ảnh) | PNG lưu tại {OUT}")
    print(f"  SHA file duy nhất: {len({i['h_file'] for i in items})}/{N} | SHA pixel duy nhất: {len({i['h_pix'] for i in items})}/{N}")
    # kiểm tra PNG đọc lại khớp
    import cv2
    rb = cv2.imread(str(OUT / f"{items[0]['name']}.png"), cv2.IMREAD_UNCHANGED)
    assert rb.dtype == np.uint8 and np.array_equal(rb, items[0]["u8"]), "PNG đọc lại không khớp"
    print("  PNG 8-bit đọc lại khớp pixel: OK")

    # ---- Chèn 3 bản sao giả để kiểm tra độ bắt
    base = items[0]["u8"]
    fakes = {"fake_identical": base.copy(), "fake_rot90": np.rot90(base).copy(), "fake_flip": base[:, ::-1].copy()}
    all_u8 = [i["u8"] for i in items] + list(fakes.values())
    names = [i["name"] for i in items] + list(fakes)
    pids = [i["pid"] for i in items] + [items[0]["pid"]] * 3

    # ---- Lớp 2
    t0 = time.perf_counter()
    vecs = np.stack([du.ncc_vector(a).ravel() for a in all_u8])
    t_vec = time.perf_counter() - t0
    t0 = time.perf_counter()
    ncc = du.ncc_matrix_8orient(vecs)
    t_ncc = time.perf_counter() - t0
    n = len(all_u8)
    print(f"[Lớp 2] vector hóa {n} ảnh: {t_vec:.2f}s | ma trận NCC 8 hướng {n}x{n}: {t_ncc:.2f}s")

    pairs = du.find_duplicate_pairs(ncc, 0.98)
    print(f"  Cặp NCC>=0.98: {len(pairs)}")
    for i, j, v in sorted(pairs, key=lambda x: -x[2]):
        print(f"   {names[i]} ~ {names[j]} | NCC={v:.4f} | cùng PID={pids[i] == pids[j]}")
    found = {(i, j) for i, j, _ in pairs}
    for k in range(N, N + 3):
        assert (0, k) in found, f"BUG: không bắt được {names[k]}"
    print("  Bắt đủ 3 bản sao giả (trùng hệt / xoay 90° / lật): OK")

    iu = np.triu_indices(N, 1)
    real = ncc[:N, :N][iu]
    print(f"  NCC giữa các ảnh thật: max={real.max():.3f} mean={real.mean():.3f} p99={np.percentile(real, 99):.3f}")

    # ---- Ngoại suy toàn tập 3064 ảnh
    full = 3064
    est1 = t1 / N * full
    est2 = t_ncc * (full / n) ** 2
    print(f"[Ước tính toàn tập {full} ảnh] Lớp 1 ~ {est1 / 60:.1f} phút | Lớp 2 (NCC) ~ {est2 / 60:.1f} phút | RAM ma trận ~ {full * full * 4 / 1e6:.0f} MB")


if __name__ == "__main__":
    main()

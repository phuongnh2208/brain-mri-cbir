"""Tiện ích lọc trùng Lớp 1 (SHA-256 + PNG 8-bit) và Lớp 2 (NCC bất biến 8 hướng)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

NCC_SIZE = 128


# ---------------------------------------------------------------- Lớp 1
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """SHA-256 trên luồng byte của tệp gốc."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def crop_black_border(img: np.ndarray, thr_ratio: float = 0.02) -> np.ndarray:
    """Cắt viền đen thừa theo khung bao của vùng sáng (> thr_ratio * max)."""
    img = np.asarray(img)
    mx = float(img.max())
    if mx <= 0:
        return img
    ys, xs = np.where(img > thr_ratio * mx)
    if len(ys) == 0:
        return img
    return img[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]


def to_uint8_p1_p99(img: np.ndarray, p_lo: float = 1, p_hi: float = 99) -> np.ndarray:
    """Cắt phân vị 1-99% rồi đưa về uint8 [0, 255]."""
    f = img.astype(np.float32)
    lo, hi = np.percentile(f, (p_lo, p_hi))
    return (np.clip((f - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8)


def sha256_pixels(arr: np.ndarray) -> str:
    """SHA-256 trên mảng điểm ảnh đã giải mã (kèm shape + dtype để tránh va chạm)."""
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f"{a.shape}|{a.dtype}".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def save_png8(arr_u8: np.ndarray, out_path: Path) -> None:
    """Lưu PNG 8-bit không nén mất mát, không metadata nguồn."""
    assert arr_u8.dtype == np.uint8 and arr_u8.ndim == 2
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), arr_u8, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    assert ok, f"Không ghi được {out_path}"


# ---------------------------------------------------------------- Lớp 2
def ncc_vector(img_u8: np.ndarray, size: int = NCC_SIZE) -> np.ndarray:
    """Cắt viền, resize size×size, chuẩn hóa z-score, trả vector float32 phẳng."""
    c = crop_black_border(img_u8)
    r = cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    r -= r.mean()
    r /= (r.std() + 1e-8)
    return r


def d4_transforms(m: np.ndarray) -> list[np.ndarray]:
    """8 phép biến đổi nhị diện D4: 4 góc xoay x (không lật / lật ngang)."""
    out = []
    for flip in (False, True):
        base = m[:, ::-1] if flip else m
        for k in range(4):
            out.append(np.rot90(base, k))
    return out


def ncc_matrix_8orient(vecs: np.ndarray, size: int = NCC_SIZE) -> np.ndarray:
    """Ma trận NCC N×N lấy max qua 8 hướng. vecs: (N, size*size) đã z-score."""
    n = vecs.shape[0]
    imgs = vecs.reshape(n, size, size)
    best = np.full((n, n), -1.0, dtype=np.float32)
    d = size * size
    for t in range(8):
        tv = np.stack([d4_transforms(im)[t] for im in imgs]).reshape(n, d)
        best = np.maximum(best, (vecs @ tv.T) / d)
    return best


def transform_batch(imgs: np.ndarray, t: int) -> np.ndarray:
    """Áp phép D4 thứ t (0-7) cho cả lô ảnh (N,H,W); cùng thứ tự với d4_transforms."""
    flip, k = divmod(t, 4)
    x = imgs[:, :, ::-1] if flip else imgs
    return np.rot90(x, k, axes=(1, 2))


def ncc_cross_best(q: np.ndarray, g: np.ndarray, size: int = NCC_SIZE, chunk: int = 1000) -> np.ndarray:
    """Ma trận NCC (nq, ng) lấy max qua 8 hướng của g; q, g: (n, size*size) đã z-score."""
    nq, ng, d = len(q), len(g), size * size
    gi = g.reshape(ng, size, size)
    best = np.full((nq, ng), -1.0, dtype=np.float32)
    for t in range(8):
        gt = np.ascontiguousarray(transform_batch(gi, t)).reshape(ng, d)
        for s in range(0, nq, chunk):
            blk = (q[s:s + chunk] @ gt.T) / d
            np.maximum(best[s:s + chunk], blk, out=best[s:s + chunk])
    return best


def find_duplicate_pairs(ncc: np.ndarray, thr: float = 0.98) -> list[tuple[int, int, float]]:
    """Các cặp (i<j) có NCC >= thr."""
    iu, ju = np.triu_indices(ncc.shape[0], k=1)
    sel = ncc[iu, ju] >= thr
    return [(int(i), int(j), float(ncc[i, j])) for i, j in zip(iu[sel], ju[sel])]

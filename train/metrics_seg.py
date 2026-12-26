"""Chỉ số đánh giá phân đoạn nhị phân (Dice, IoU, HD95 theo pixel) và khôi phục tọa độ mask."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, distance_transform_edt


from data.binary_mask import binary


@dataclass(frozen=True)
class SliceMap:
    image_id: str
    pid: str
    array: np.ndarray


def probability(p: np.ndarray) -> np.ndarray:
    if not isinstance(p, np.ndarray) or p.ndim != 2 or not p.size or p.dtype.kind not in "fui" or not (0 <= p.min() and p.max() <= 1):
        raise ValueError("Expected a finite 2D probability map in [0,1]")
    return p


def mask_pair(pred, gt):
    if pred.shape != gt.shape:
        raise ValueError(f"Mask shape mismatch: {pred.shape} vs {gt.shape}")
    return binary(pred), binary(gt)


def restore_prob_to_original(prob_map: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """Khôi phục bản đồ xác suất (H_in, W_in) về kích thước ảnh gốc (orig_h, orig_w) bằng nội suy tuyến tính."""
    probability(prob_map)
    if prob_map.shape == (orig_h, orig_w):
        return prob_map.astype(np.float32, copy=False)
    restored = cv2.resize(prob_map.astype(np.float32), (int(orig_w), int(orig_h)), interpolation=cv2.INTER_LINEAR)
    return probability(restored)


def restore_mask_to_original(mask_bin: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
    """Khôi phục mask nhị phân (H_in, W_in) về kích thước ảnh gốc (orig_h, orig_w) bằng nearest-neighbor."""
    src = binary(mask_bin).astype(np.uint8)
    if src.shape == (orig_h, orig_w):
        return src
    restored = cv2.resize(src, (int(orig_w), int(orig_h)), interpolation=cv2.INTER_NEAREST)
    return (restored > 0).astype(np.uint8)


def compute_dice_iou(pred_bin: np.ndarray, gt_bin: np.ndarray) -> tuple[float, float]:
    """Tính Dice (DSC) và IoU (Jaccard) cho 1 lát cắt nhị phân.

    Quy tắc xử lý mask rỗng:
    - Cả pred và gt đều rỗng -> Dice = 1.0, IoU = 1.0.
    - Một bên rỗng, một bên không rỗng -> Dice = 0.0, IoU = 0.0.
    """
    p, g = mask_pair(pred_bin, gt_bin)
    p_sum = int(p.sum())
    g_sum = int(g.sum())
    if p_sum == 0 and g_sum == 0:
        return 1.0, 1.0
    if p_sum == 0 or g_sum == 0:
        return 0.0, 0.0
    inter = int(np.logical_and(p, g).sum())
    union = int(np.logical_or(p, g).sum())
    dice = float(2.0 * inter / (p_sum + g_sum))
    iou = float(inter / union) if union > 0 else 0.0
    return dice, iou


def _extract_surface(mask_bool: np.ndarray) -> np.ndarray:
    """Trích xuất tập điểm biên (surface pixels) với kết nối 8 lân cận."""
    if not mask_bool.any():
        return mask_bool
    structure = np.ones((3, 3), dtype=bool)
    eroded = binary_erosion(mask_bool, structure=structure, border_value=0)
    surface = np.logical_xor(mask_bool, eroded)
    return surface if surface.any() else mask_bool


def compute_hd95(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    """Tính 95th-percentile Hausdorff Distance (đơn vị: pixel) cho 1 lát cắt nhị phân.

    Quy tắc xử lý mask rỗng rõ ràng:
    - Cả pred và gt đều rỗng -> 0.0 px.
    - Một bên rỗng, một bên không rỗng -> np.nan (không xác định hình học; ghi nhận riêng số ca rỗng).
    """
    p, g = mask_pair(pred_bin, gt_bin)
    p_any = bool(p.any())
    g_any = bool(g.any())
    if not p_any and not g_any:
        return 0.0
    if not p_any or not g_any:
        return float("nan")

    p_surf = _extract_surface(p)
    g_surf = _extract_surface(g)

    dt_g = distance_transform_edt(~g_surf)
    dt_p = distance_transform_edt(~p_surf)
    d_p_to_g = dt_g[p_surf]
    d_g_to_p = dt_p[g_surf]
    all_dists = np.concatenate([d_p_to_g, d_g_to_p])
    return float(np.percentile(all_dists, 95))


def evaluate_probs_at_threshold(
    probs: list[SliceMap],
    gts: list[SliceMap],
    meta_df: pd.DataFrame,
    threshold: float,
    compute_hd: bool = True,
) -> tuple[dict, pd.DataFrame]:
    """Đánh giá toàn tập theo 1 ngưỡng nhị phân hóa xác định trước."""
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Invalid probability threshold")
    if not len(meta_df) or len(probs) != len(meta_df) or len(gts) != len(meta_df):
        raise ValueError("Incomplete evaluation cohort")
    ids = meta_df[["image_id", "patient_or_cluster_id"]]
    if ids.isna().any().any() or ids.astype(str).apply(lambda col: col.str.strip().eq("")).any().any() or ids.image_id.duplicated().any():
        raise ValueError("Missing or duplicate identity")
    records = []
    for i, key in enumerate(ids.itertuples(index=False, name=None)):
        pred, gt = probs[i], gts[i]
        if any(not isinstance(m, SliceMap) or (m.image_id, m.pid) != key for m in (pred, gt)):
            raise ValueError(f"Prediction/GT identity mismatch at {key}")
        p_bin = probability(pred.array) >= threshold
        g_bin = binary(gt.array)
        dice, iou = compute_dice_iou(p_bin, g_bin)
        hd95 = compute_hd95(p_bin, g_bin) if compute_hd else float("nan")
        r = meta_df.iloc[i]
        gt_empty = bool(g_bin.sum() == 0)
        pred_empty = bool(p_bin.sum() == 0)
        records.append(
            {
                "image_id": str(r["image_id"]),
                "patient_or_cluster_id": str(r["patient_or_cluster_id"]),
                "class_label": str(r["class_label"]),
                "dice": dice,
                "iou": iou,
                "hd95_px": hd95,
                "gt_area_ratio": float(g_bin.mean()),
                "pred_area_ratio": float(p_bin.mean()),
                "gt_empty": gt_empty,
                "pred_empty": pred_empty,
            }
        )
    df = pd.DataFrame(records)
    tumor_df = df[~df["gt_empty"]]
    hd_valid = tumor_df["hd95_px"].dropna()
    summary = {
        "threshold": round(float(threshold), 4),
        "n_images": int(len(df)),
        "n_tumor_images": int(len(tumor_df)),
        "n_pids": int(df["patient_or_cluster_id"].nunique()),
        "tumor_only_dice": round(float(tumor_df["dice"].mean()), 6) if len(tumor_df) else float("nan"),
        "tumor_only_dice_std": round(float(tumor_df["dice"].std(ddof=1)), 6) if len(tumor_df) > 1 else 0.0,
        "tumor_only_iou": round(float(tumor_df["iou"].mean()), 6) if len(tumor_df) else float("nan"),
        "tumor_only_iou_std": round(float(tumor_df["iou"].std(ddof=1)), 6) if len(tumor_df) > 1 else 0.0,
        "hd95_px_mean": round(float(hd_valid.mean()), 4) if len(hd_valid) else float("nan"),
        "hd95_px_median": round(float(hd_valid.median()), 4) if len(hd_valid) else float("nan"),
        "hd95_undefined_empty_pred": int(tumor_df["pred_empty"].sum()),
        "all_slices_dice": "N/A",  # Figshare 100% có u theo quy tắc mri_thesis_rules.md
        "fmr_pct": "N/A",
    }
    return summary, df


def sweep_thresholds(
    probs: list[SliceMap],
    gts: list[SliceMap],
    meta_df: pd.DataFrame,
    t_min: float = 0.35,
    t_max: float = 0.65,
    step: float = 0.05,
) -> tuple[float, pd.DataFrame]:
    """Quét ngưỡng nhị phân hóa trên Validation và chọn ngưỡng tối ưu theo Tumor-Only Dice."""
    n_steps = int(round((t_max - t_min) / step)) + 1
    thresholds = [round(t_min + k * step, 4) for k in range(n_steps)]
    rows = []
    for t in thresholds:
        s, _ = evaluate_probs_at_threshold(probs, gts, meta_df, threshold=t, compute_hd=False)
        rows.append(s)
    sweep_df = pd.DataFrame(rows)
    best_idx = int(sweep_df["tumor_only_dice"].idxmax())
    best_t = float(sweep_df.loc[best_idx, "threshold"])
    return best_t, sweep_df

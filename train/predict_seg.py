"""Xuất dự đoán phân đoạn (Train in-sample + Validation) phục vụ thiết kế ROI & Adaptive Fusion (Nhiệm vụ 4).

Lưu ý khoa học bắt buộc:
- Dự đoán trên tập Train từ checkpoint huấn luyện trên Train được đánh dấu rõ `in_sample = True`
  và KHÔNG được sử dụng trực tiếp để tuyên bố kiểm soát stacking leakage khi huấn luyện
  Quality Estimator hoặc Adaptive Gating.
- Tập Test hoàn toàn KHÓA và không được xuất dự đoán trong giai đoạn này.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.dataset import BrainMRIDataset, get_transforms  # noqa: E402
from models.segmenters import build_segmenter  # noqa: E402
from train.seg_provenance import resolve_run
from train.metrics_seg import probability, restore_prob_to_original  # noqa: E402
from train.train_seg import load_figshare_seg_splits, read_gray_unicode  # noqa: E402


def write_png_unicode(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise RuntimeError(f"Không mã hóa được PNG: {path}")
    buf.tofile(str(path))


def compute_prediction_stats(prob_orig: np.ndarray, mask_orig: np.ndarray) -> dict[str, object]:
    """Tính các đặc trưng thống kê trên probability map & binary mask ở hệ tọa độ ảnh gốc."""
    probability(prob_orig)
    eps = 1e-7
    p = np.clip(prob_orig.astype(np.float64), eps, 1.0 - eps)
    entropy_map = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
    mean_entropy = float(entropy_map.mean())

    fg = mask_orig > 0
    area_ratio = float(fg.mean())
    empty_flag = not bool(fg.any())
    mean_fg_prob = float(prob_orig[fg].mean()) if not empty_flag else 0.0

    num_labels, _ = cv2.connectedComponents(mask_orig.astype(np.uint8), connectivity=8)
    cc_count = max(0, int(num_labels) - 1)
    return {
        "mask_area_ratio": round(area_ratio, 6),
        "mean_foreground_prob": round(mean_fg_prob, 6),
        "prediction_entropy": round(mean_entropy, 6),
        "connected_component_count": cc_count,
        "empty_mask_flag": empty_flag,
    }


@torch.inference_mode()
def export_split_predictions(
    model: torch.nn.Module,
    df: pd.DataFrame,
    split_name: str,
    in_sample: bool,
    default_cfg: dict,
    threshold: float,
    ckpt_sha: str,
    out_root: Path,
    device: torch.device,
    batch_size: int = 16,
    published_root: Path | None = None,
) -> pd.DataFrame:
    if split_name not in ("train", "val") or not df.split.eq(split_name).all() or in_sample != (split_name == "train"):
        raise ValueError("Forbidden split or mode")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1 or df.image_id.duplicated().any():
        raise ValueError("Invalid threshold or duplicate prediction ID")
    published_root = published_root or out_root
    model.eval()
    tf_eval = get_transforms(default_cfg, is_train=False, norm_mode="imagenet")
    loader = DataLoader(BrainMRIDataset(df, tf_eval, task="seg"), batch_size=batch_size, shuffle=False, num_workers=0)

    probs_224: list[np.ndarray] = []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        p = torch.sigmoid(model(x).float()).cpu().numpy()[:, 0]
        rows = df.iloc[len(probs_224):len(probs_224) + len(p)]
        if list(batch["image_id"]) != rows.image_id.tolist() or list(batch["pid"]) != rows.patient_or_cluster_id.tolist():
            raise ValueError("Prediction alignment mismatch")
        probs_224.extend([p[i] for i in range(p.shape[0])])

    mask_dir = out_root / split_name / "masks_orig"
    prob_dir = out_root / split_name / "probs_orig_u16"
    mask_dir.mkdir(parents=True, exist_ok=True)
    prob_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for idx, r in enumerate(df.itertuples()):
        img_orig = read_gray_unicode(Path(str(r.image_path)))
        oh, ow = img_orig.shape
        prob_orig = restore_prob_to_original(probs_224[idx], oh, ow)
        mask_orig = (prob_orig >= threshold).astype(np.uint8)

        m_path = mask_dir / f"{r.image_id}.png"
        p_path = prob_dir / f"{r.image_id}.png"
        write_png_unicode(m_path, mask_orig * 255)
        # Lưu probability map chuẩn xác 16-bit [0..65535] ở hệ tọa độ gốc (tiết kiệm dung lượng, sai số < 1.6e-5)
        write_png_unicode(p_path, np.rint(np.clip(prob_orig, 0.0, 1.0) * 65535.0).astype(np.uint16))

        stats = compute_prediction_stats(prob_orig, mask_orig)
        rows.append(
            {
                "image_id": str(r.image_id),
                "patient_or_cluster_id": str(r.patient_or_cluster_id),
                "class_label": str(r.class_label),
                "split": split_name,
                "in_sample": bool(in_sample),
                "in_sample_leakage_warning": (
                    "IN_SAMPLE_TRAIN_PREDICTION_DO_NOT_USE_AS_OOF_FOR_GATING_OR_QUALITY_ESTIMATOR"
                    if in_sample
                    else "OUT_OF_SAMPLE_VALIDATION"
                ),
                "checkpoint_sha256": ckpt_sha,
                "segmentation_threshold": float(threshold),
                "orig_height": int(oh),
                "orig_width": int(ow),
                "model_input_size": default_cfg["preprocess"]["image_size"],
                "coord_system": "original_image_coords_via_bilinear_prob_resize",
                "pred_mask_path": (published_root / m_path.relative_to(out_root)).as_posix(),
                "pred_prob_u16_path": (published_root / p_path.relative_to(out_root)).as_posix(),
                **stats,
            }
        )
    out_df = pd.DataFrame(rows)
    csv_name = f"{split_name}_predictions_insample.csv" if in_sample else f"{split_name}_predictions.csv"
    out_df.to_csv(out_root / csv_name, index=False)
    return out_df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seg-config", default="configs/segmentation.yaml")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    default_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seg_cfg = yaml.safe_load(Path(args.seg_config).read_text(encoding="utf-8"))
    exp_dir = Path(seg_cfg["experiment"]["output_dir"])
    ckpt_path = Path(args.checkpoint) if args.checkpoint else (exp_dir / "best_model.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    snapshot, threshold, ckpt_sha, config_id, summary = resolve_run(ckpt_path, ckpt, default_cfg, args.threshold)
    train_df, val_df, data_info = load_figshare_seg_splits(default_cfg, snapshot, allow_test=False, verify_all_masks=False)
    if data_info["manifest_sha256"] != summary["manifest_sha256"]:
        raise ValueError("Checkpoint manifest mismatch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_segmenter(snapshot["model"]["name"], snapshot, pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    out_root = Path(args.out_dir) if args.out_dir else ckpt_path.parent / "predictions"
    if out_root.exists():
        raise FileExistsError(f"Prediction cache already exists: {out_root}")
    out_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".seg-export-", dir=out_root.parent) as tmp:
        staging = Path(tmp) / "predictions"
        df_tr = export_split_predictions(model, train_df, "train", True, default_cfg, threshold, ckpt_sha, staging, device, published_root=out_root)
        df_va = export_split_predictions(model, val_df, "val", False, default_cfg, threshold, ckpt_sha, staging, device, published_root=out_root)

        meta = {
            "config_fingerprint": config_id,
            "inference_precision": "float32",
            "ordered_image_ids": {"train": train_df.image_id.tolist(), "val": val_df.image_id.tolist()},
            "checkpoint": ckpt_path.as_posix(),
            "checkpoint_sha256": ckpt_sha,
            "segmentation_threshold": threshold,
            "manifest_sha256": data_info["manifest_sha256"],
            "test_locked": True,
            "train_count": len(df_tr),
            "train_in_sample": True,
            "train_empty_masks": int(df_tr["empty_mask_flag"].sum()),
            "val_count": len(df_va),
            "val_in_sample": False,
            "val_empty_masks": int(df_va["empty_mask_flag"].sum()),
            "leakage_note": (
                "Dự đoán trên tập Train là IN-SAMPLE từ checkpoint đã huấn luyện trên toàn bộ Train; "
                "tuyệt đối không dùng làm OOF sạch cho Quality Estimator hoặc Adaptive Gating."
            ),
        }
        (staging / "export_summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        staging.rename(out_root)
    print("EXPORT PREDICTIONS OK:", json.dumps(meta, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

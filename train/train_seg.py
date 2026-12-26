"""Huấn luyện & đánh giá Segmentation Baseline (ResNet-50 + U-Net) trên Figshare (Test khóa).

Chế độ:
  --mode smoke : GPU smoke test trên tập con tách biệt PID bên trong Figshare Train.
  --mode train : Huấn luyện đầy đủ trên Figshare Train (2.151) / Validation (458), quét ngưỡng [0.35, 0.65].
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cbir.morphology_lock import CFG as LOCKED_MORPH_CFG, verify_lock  # noqa: E402
from data.binary_mask import read_mask
from data.dataset import BrainMRIDataset, _seed_worker, get_transforms  # noqa: E402
from models.segmenters import build_segmenter  # noqa: E402
from train.losses_seg import BCEDiceLoss  # noqa: E402
from train.metrics_seg import (  # noqa: E402
    SliceMap, probability,
    compute_dice_iou,
    evaluate_probs_at_threshold,
    restore_prob_to_original,
    sweep_thresholds,
)
from train.train_cls import build_warmup_cosine_scheduler  # noqa: E402
from train.seg_provenance import fingerprint
from train.utils import get_git_commit, seed_everything  # noqa: E402

MANIFEST_SHA_FILE = Path("data/processed/master_manifest.csv.sha256")
DEFAULT_SEG_CFG = Path("configs/segmentation.yaml")


def read_gray_unicode(path: Path) -> np.ndarray:
    arr = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh/mask: {path}")
    return img


def verify_manifest_sha256(manifest_path: Path) -> str:
    expected = MANIFEST_SHA_FILE.read_text(encoding="utf-8").strip().split()[0].lower()
    actual = hashlib.sha256(manifest_path.read_bytes()).hexdigest().lower()
    if actual != expected:
        raise RuntimeError(f"Manifest SHA-256 mismatch! expected={expected}, actual={actual}")
    return actual


def load_figshare_seg_splits(
    default_cfg: dict,
    seg_cfg: dict,
    allow_test: bool = False,
    verify_all_masks: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Nạp Figshare Train (2.151 / 162 PID) và Validation (458 / 34 PID); khóa tuyệt đối Test."""
    if allow_test or not bool(seg_cfg["data"].get("lock_test", True)):
        raise PermissionError("Tập Test đang bị KHÓA trong giai đoạn thực nghiệm này. Không được phép mở Test!")

    if default_cfg["preprocess"]["image_size"] != seg_cfg["data"]["image_size"] or seg_cfg["data"]["norm_mode"] != "imagenet":
        raise ValueError("Inconsistent segmentation preprocessing")
    source = str(seg_cfg["data"]["source"])
    if source != "figshare":
        raise ValueError(f"Chỉ cho phép huấn luyện trên Figshare, nhận: {source}")

    manifest_path = Path(default_cfg["paths"]["manifest"])
    manifest_sha = verify_manifest_sha256(manifest_path)

    df = pd.read_csv(manifest_path, keep_default_na=False)
    df["label_id"] = df["label_id"].astype(int)
    fig = df[df["source_dataset"] == "figshare"].copy()

    train_df = fig[fig["split"] == "train"].sort_values("image_id").reset_index(drop=True)
    val_df = fig[fig["split"] == "val"].sort_values("image_id").reset_index(drop=True)

    assert len(train_df) == 2151 and train_df["patient_or_cluster_id"].nunique() == 162, "Sai kích thước Figshare Train!"
    assert len(val_df) == 458 and val_df["patient_or_cluster_id"].nunique() == 34, "Sai kích thước Figshare Val!"

    # Kiểm tra không giao PID, Image ID, và h_pix (nếu có)
    tr_pids = set(train_df["patient_or_cluster_id"])
    va_pids = set(val_df["patient_or_cluster_id"])
    assert not (tr_pids & va_pids), "PHÁT HIỆN RÒ RỈ PID giữa Train và Validation!"

    tr_ids = set(train_df["image_id"])
    va_ids = set(val_df["image_id"])
    assert not (tr_ids & va_ids), "PHÁT HIỆN RÒ RỈ image_id giữa Train và Validation!"

    hpix_checked = False
    for col in ("h_pix", "pixel_sha256", "pixel_hash"):
        if col in df.columns:
            tr_h = set(train_df[col])
            va_h = set(val_df[col])
            assert not (tr_h & va_h), f"PHÁT HIỆN RÒ RỈ {col} giữa Train và Validation!"
            hpix_checked = True

    mask_check = {"checked": 0, "valid_shapes": True, "valid_values": True}
    if verify_all_masks:
        for sub in (train_df, val_df):
            for r in sub.itertuples():
                ip = Path(str(r.image_path))
                mp = Path(str(r.mask_path))
                img = read_gray_unicode(ip)
                read_mask(mp, img.shape)
                mask_check["checked"] += 1

    info = {
        "manifest_sha256": manifest_sha,
        "source": "figshare",
        "train_images": len(train_df),
        "train_pids": len(tr_pids),
        "val_images": len(val_df),
        "val_pids": len(va_pids),
        "test_locked": True,
        "pid_overlap": 0,
        "image_id_overlap": 0,
        "hpix_checked": hpix_checked,
        "mask_check": mask_check,
    }
    return train_df, val_df, info


def build_seg_loaders(
    default_cfg: dict,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    micro_batch: int,
    seed: int,
    num_workers: int,
    norm_mode: str = "imagenet",
) -> tuple[DataLoader, DataLoader]:
    tf_train = get_transforms(default_cfg, is_train=True, norm_mode=norm_mode)
    tf_train.set_random_seed(seed)
    tf_eval = get_transforms(default_cfg, is_train=False, norm_mode=norm_mode)
    # Đảm bảo tuyệt đối không có VerticalFlip
    for tf in (tf_train, tf_eval):
        for t in tf.transforms:
            if "VerticalFlip" in type(t).__name__:
                raise RuntimeError("CẤM VerticalFlip trong pipeline phân đoạn!")

    gen = torch.Generator()
    gen.manual_seed(seed)
    pw = num_workers > 0

    tr_loader = DataLoader(
        BrainMRIDataset(train_df, tf_train, task="seg"),
        batch_size=micro_batch,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=pw,
        worker_init_fn=_seed_worker,
        generator=gen,
        drop_last=False,
    )
    va_loader = DataLoader(
        BrainMRIDataset(val_df, tf_eval, task="seg"),
        batch_size=micro_batch * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=pw,
    )
    return tr_loader, va_loader


@torch.inference_mode()
def evaluate_loader_224(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: BCEDiceLoss,
    device: torch.device,
    threshold: float = 0.5,
) -> dict:
    """Đánh giá nhanh trên lưới 224x224 trong vòng lặp huấn luyện (chọn checkpoint theo Tumor-Only Dice)."""
    model.eval()
    loss_sum, bce_sum, dice_loss_sum, n_seen = 0.0, 0.0, 0.0, 0
    dices, ious = [], []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["mask"].to(device, non_blocking=True)
        logits = model(x)
        tot, bce, dl = criterion.forward_with_components(logits, y)
        bs = x.size(0)
        loss_sum += float(tot.item()) * bs
        bce_sum += float(bce.item()) * bs
        dice_loss_sum += float(dl.item()) * bs
        n_seen += bs

        probs = torch.sigmoid(logits.float()).cpu().numpy()[:, 0]
        gts = y.cpu().numpy()[:, 0]
        for p, g in zip(probs, gts):
            probability(p)
            if not g.any():
                continue
            d, j = compute_dice_iou((p >= threshold).astype(np.uint8), (g > 0.5).astype(np.uint8))
            dices.append(d)
            ious.append(j)
    if not dices:
        raise ValueError("No nonempty GT for checkpoint selection")
    return {
        "val_loss": round(loss_sum / max(n_seen, 1), 6),
        "val_bce": round(bce_sum / max(n_seen, 1), 6),
        "val_dice_loss": round(dice_loss_sum / max(n_seen, 1), 6),
        "val_tumor_dice": round(float(np.mean(dices)), 6),
        "val_tumor_iou": round(float(np.mean(ious)), 6),
    }


@torch.inference_mode()
def predict_val_original_coords(
    model: torch.nn.Module,
    val_df: pd.DataFrame,
    default_cfg: dict,
    device: torch.device,
    batch_size: int = 16,
) -> tuple[list[SliceMap], list[SliceMap], float]:
    """Suy luận Validation, khôi phục probability map về hệ tọa độ ảnh gốc (512x512) và đo latency BS=1."""
    model.eval()
    tf_eval = get_transforms(default_cfg, is_train=False, norm_mode="imagenet")
    loader = DataLoader(BrainMRIDataset(val_df, tf_eval, task="seg"), batch_size=batch_size, shuffle=False, num_workers=0)

    probs_224 = []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        logits = model(x)
        p = torch.sigmoid(logits.float()).cpu().numpy()[:, 0]
        probs_224.extend(SliceMap(i, pid, a) for i, pid, a in zip(batch["image_id"], batch["pid"], p, strict=True))

    # Khôi phục về kích thước ảnh gốc (512x512) & đọc GT gốc
    probs_orig, gts_orig = [], []
    for idx, r in enumerate(val_df.itertuples()):
        pred = probs_224[idx]
        if (pred.image_id, pred.pid) != (r.image_id, r.patient_or_cluster_id):
            raise ValueError(f"Misaligned inference at {r.image_id}")
        gt = read_mask(Path(r.mask_path), read_gray_unicode(Path(r.image_path)).shape)
        probs_orig.append(SliceMap(pred.image_id, pred.pid, restore_prob_to_original(pred.array, *gt.shape)))
        gts_orig.append(SliceMap(r.image_id, r.patient_or_cluster_id, gt))
    # Đo độ trễ suy luận BS=1 trên GPU (50 lần sau 10 lần warmup)
    size = default_cfg["preprocess"]["image_size"]
    dummy = torch.randn(1, 3, size, size, device=device)
    for _ in range(10):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    times_ms = []
    for _ in range(50):
        t0 = time.perf_counter()
        _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    median_ms = float(np.median(times_ms))
    return probs_orig, gts_orig, round(median_ms, 3)


def make_seg_plots(
    history_df: pd.DataFrame,
    sweep_df: pd.DataFrame,
    best_t: float,
    per_img_df: pd.DataFrame,
    val_df: pd.DataFrame,
    probs_orig: list[SliceMap],
    gts_orig: list[SliceMap],
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Training curve
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train Loss (BCE+Dice)", color="#2b6cb0")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Val Loss (BCE+Dice)", color="#dd6b20")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("ResNet-50 + U-Net — Loss Curve", fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.35)

    best_idx = int(history_df["val_tumor_dice"].idxmax())
    best_ep = int(history_df.loc[best_idx, "epoch"])
    best_d = float(history_df.loc[best_idx, "val_tumor_dice"])
    axes[1].plot(history_df["epoch"], history_df["val_tumor_dice"], label="Val Tumor-Only Dice (@0.50)", color="#2f855a")
    axes[1].plot(history_df["epoch"], history_df["val_tumor_iou"], "--", label="Val Mean IoU (@0.50)", color="#4a5568")
    axes[1].axvline(best_ep, color="#e53e3e", linestyle=":", label=f"Best Ep {best_ep} (Dice={best_d:.4f})")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_title("ResNet-50 + U-Net — Validation Dice & IoU", fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"training_curve.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Threshold sweep
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(sweep_df["threshold"], sweep_df["tumor_only_dice"], "o-", color="#2b6cb0", label="Tumor-Only Dice")
    ax.plot(sweep_df["threshold"], sweep_df["tumor_only_iou"], "s--", color="#2f855a", label="Mean IoU")
    ax.axvline(best_t, color="#e53e3e", linestyle=":", label=f"Selected τ = {best_t:.2f}")
    ax.set_xlabel("Segmentation Threshold (τ)")
    ax.set_ylabel("Validation Score (Original 512×512)")
    ax.set_title("Validation Threshold Sweep [0.35, 0.65]", fontweight="bold")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"threshold_sweep.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Qualitative examples: 3 good, 3 medium, 3 poor
    order = np.argsort(per_img_df["dice"].to_numpy())
    n = len(order)
    poor_idx = order[:3].tolist()
    med_idx = order[n // 2 - 1 : n // 2 + 2].tolist()
    good_idx = order[-3:][::-1].tolist()
    selected = [("Tốt", i) for i in good_idx] + [("Trung bình", i) for i in med_idx] + [("Kém", i) for i in poor_idx]

    fig, axes = plt.subplots(len(selected), 4, figsize=(11.5, 2.3 * len(selected)))
    col_titles = ["Ảnh MRI gốc", "Ground Truth Mask", f"Predicted Mask (τ={best_t:.2f})", "Overlay (TP=Xanh, FP=Đỏ, FN=Vàng)"]
    for r_i, (group_lbl, idx) in enumerate(selected):
        row = val_df.iloc[idx]
        img = read_gray_unicode(Path(str(row["image_path"])))
        gt = gts_orig[idx].array
        pr = (probs_orig[idx].array >= best_t).astype(np.uint8)
        d_val = float(per_img_df.loc[idx, "dice"])
        hd_val = per_img_df.loc[idx, "hd95_px"]
        hd_str = f"{hd_val:.1f}px" if pd.notna(hd_val) else "NaN"

        rgb = np.stack([img, img, img], axis=-1).astype(np.float32)
        overlay = rgb.copy()
        tp = (pr == 1) & (gt == 1)
        fp = (pr == 1) & (gt == 0)
        fn = (pr == 0) & (gt == 1)
        overlay[tp] = overlay[tp] * 0.45 + np.array([0, 220, 80]) * 0.55
        overlay[fp] = overlay[fp] * 0.45 + np.array([240, 40, 40]) * 0.55
        overlay[fn] = overlay[fn] * 0.45 + np.array([240, 210, 30]) * 0.55
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)

        axes[r_i, 0].imshow(img, cmap="gray")
        axes[r_i, 1].imshow(gt, cmap="gray", vmin=0, vmax=1)
        axes[r_i, 2].imshow(pr, cmap="gray", vmin=0, vmax=1)
        axes[r_i, 3].imshow(overlay)
        axes[r_i, 0].set_ylabel(
            f"[{group_lbl}]\n{row['image_id']}\n{row['class_label']}\nDice={d_val:.3f}\nHD95={hd_str}",
            fontsize=8,
            rotation=0,
            labelpad=52,
            va="center",
        )
        for c_i in range(4):
            axes[r_i, c_i].set_xticks([])
            axes[r_i, c_i].set_yticks([])
            if r_i == 0:
                axes[r_i, c_i].set_title(col_titles[c_i], fontsize=9.5, fontweight="bold")
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"qualitative_examples.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_smoke_test(default_cfg: dict, seg_cfg: dict) -> dict:
    """GPU smoke test trên tập con Train/Val nội bộ tách biệt PID bên trong Figshare Train."""
    train_df, _, data_info = load_figshare_seg_splits(default_cfg, seg_cfg, allow_test=False, verify_all_masks=False)
    seed = int(seg_cfg["experiment"]["seed"])
    seed_everything(seed)

    # Tách tập con nhỏ tách biệt PID từ chính Figshare Train (4 PID/lớp train, 2 PID/lớp val)
    tr_parts, va_parts = [], []
    for _, grp in train_df.groupby("class_label"):
        pid_groups = list(grp.groupby("patient_or_cluster_id", sort=True))
        for _, rows in pid_groups[:4]:
            tr_parts.append(rows.head(4))
        for _, rows in pid_groups[4:6]:
            va_parts.append(rows.head(3))
    sub_tr = pd.concat(tr_parts, ignore_index=True)
    sub_va = pd.concat(va_parts, ignore_index=True)
    assert not (set(sub_tr["patient_or_cluster_id"]) & set(sub_va["patient_or_cluster_id"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tcfg = seg_cfg["training"]
    lcfg = seg_cfg["loss"]
    vram_limit = float(tcfg["vram_safe_limit_gb"])

    tr_loader, va_loader = build_seg_loaders(default_cfg, sub_tr, sub_va, micro_batch=8, seed=seed, num_workers=0)
    model = build_segmenter(seg_cfg["model"]["name"], seg_cfg, pretrained=True).to(device)
    criterion = BCEDiceLoss(
        bce_weight=lcfg["bce_weight"],
        dice_weight=lcfg["dice_weight"],
        batch_level=lcfg["dice_batch_level"],
        eps=lcfg["eps"],
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and bool(tcfg["amp"])))

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    epoch_losses = []
    for ep in range(1, 3):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        run_loss, n_seen = 0.0, 0
        for step_idx, batch in enumerate(tr_loader, start=1):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda" and bool(tcfg["amp"]))):
                logits = model(x)
            loss = criterion(logits, y)
            assert torch.isfinite(loss), f"Loss không hữu hạn ở smoke epoch {ep}!"
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(tcfg["grad_clip_norm"]))
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            run_loss += float(loss.item()) * x.size(0)
            n_seen += x.size(0)
        epoch_losses.append(round(run_loss / max(n_seen, 1), 6))

    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 4) if device.type == "cuda" else 0.0
    assert peak_vram_gb < vram_limit, f"VRAM vượt ngưỡng an toàn: {peak_vram_gb} >= {vram_limit} GB"

    # Kiểm tra lưu & load lại checkpoint chính xác + probability map hợp lệ [0, 1]
    smoke_dir = Path(seg_cfg["experiment"]["output_dir"]) / "smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = smoke_dir / "smoke_model.pt"
    model.eval()
    sample_batch = next(iter(va_loader))
    sx = sample_batch["image"].to(device)
    with torch.inference_mode():
        probs_before = torch.sigmoid(model(sx).float()).cpu()
    assert torch.isfinite(probs_before).all()
    assert float(probs_before.min()) >= 0.0 and float(probs_before.max()) <= 1.0

    torch.save({"state_dict": model.state_dict(), "model_name": model.model_name}, ckpt_path)
    model_reloaded = build_segmenter(seg_cfg["model"]["name"], seg_cfg, pretrained=False).to(device)
    model_reloaded.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["state_dict"], strict=True)
    model_reloaded.eval()
    with torch.inference_mode():
        probs_after = torch.sigmoid(model_reloaded(sx).float()).cpu()
    max_reload_diff = float((probs_before - probs_after).abs().max().item())
    assert max_reload_diff < 1e-6, f"Sai khác sau khi load checkpoint: {max_reload_diff}"

    report = {
        "status": "PASS",
        "device": str(device),
        "smoke_train_images": len(sub_tr),
        "smoke_train_pids": int(sub_tr["patient_or_cluster_id"].nunique()),
        "smoke_val_images": len(sub_va),
        "smoke_val_pids": int(sub_va["patient_or_cluster_id"].nunique()),
        "epoch_losses": epoch_losses,
        "peak_vram_gb": peak_vram_gb,
        "vram_safe_limit_gb": vram_limit,
        "prob_min": round(float(probs_before.min()), 6),
        "prob_max": round(float(probs_before.max()), 6),
        "checkpoint_reload_max_diff": max_reload_diff,
        "manifest_sha256": data_info["manifest_sha256"],
    }
    (smoke_dir / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    del model, model_reloaded, optimizer, scaler, tr_loader, va_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"SMOKE TEST PASS: losses={epoch_losses} | peak_vram={peak_vram_gb} GB | reload_diff={max_reload_diff:.2e}", flush=True)
    return report


def train_full(default_cfg: dict, seg_cfg: dict) -> dict:
    """Huấn luyện đầy đủ ResNet-50 + U-Net trên Figshare Train (2.151) / Val (458), kèm phục hồi OOM."""
    lock_before = verify_lock(yaml.safe_load(LOCKED_MORPH_CFG.read_text(encoding="utf-8")))
    train_df, val_df, data_info = load_figshare_seg_splits(default_cfg, seg_cfg, allow_test=False, verify_all_masks=True)
    print(
        f"[SEG DATA OK] Train={data_info['train_images']}/{data_info['train_pids']}PID | "
        f"Val={data_info['val_images']}/{data_info['val_pids']}PID | "
        f"Masks verified={data_info['mask_check']['checked']} | Test LOCKED",
        flush=True,
    )

    out_dir = Path(seg_cfg["experiment"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_snapshot.yaml").write_text(yaml.safe_dump({**seg_cfg, "preprocess": default_cfg["preprocess"]}, allow_unicode=True), encoding="utf-8")
    (out_dir / "data_integrity.json").write_text(json.dumps(data_info, indent=2), encoding="utf-8")

    tcfg = seg_cfg["training"]
    lcfg = seg_cfg["loss"]
    eff_bs = int(tcfg["effective_batch_size"])
    micro_bs = int(tcfg["micro_batch"])
    accum_steps = int(tcfg["accum_steps"])
    max_retries = int(tcfg.get("max_oom_retries", 2))
    vram_limit = float(tcfg["vram_safe_limit_gb"])
    seed = int(seg_cfg["experiment"]["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    attempt = 0
    while True:
        assert micro_bs * accum_steps == eff_bs, f"Effective BS phải = {eff_bs}, nhận {micro_bs}*{accum_steps}"
        seed_everything(seed)
        model = build_segmenter(seg_cfg["model"]["name"], seg_cfg, pretrained=True).to(device)
        params_info = model.count_parameters()
        tr_loader, va_loader = build_seg_loaders(
            default_cfg,
            train_df,
            val_df,
            micro_batch=micro_bs,
            seed=seed,
            num_workers=int(seg_cfg["data"]["num_workers"]),
            norm_mode=str(seg_cfg["data"]["norm_mode"]),
        )
        criterion = BCEDiceLoss(
            bce_weight=lcfg["bce_weight"],
            dice_weight=lcfg["dice_weight"],
            batch_level=lcfg["dice_batch_level"],
            eps=lcfg["eps"],
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))
        epochs = int(tcfg["epochs"])
        warmup = int(tcfg["warmup_epochs"])
        patience = int(tcfg["early_stopping_patience"])
        default_tau = float(tcfg["default_threshold"])
        scheduler = build_warmup_cosine_scheduler(optimizer, total_epochs=epochs, warmup_epochs=warmup)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and bool(tcfg["amp"])))
        ckpt_path = out_dir / "best_model.pt"

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        best_dice = -1.0
        best_epoch = 0
        no_improve = 0
        history = []
        t0 = time.perf_counter()

        try:
            for epoch in range(1, epochs + 1):
                ep_t0 = time.perf_counter()
                model.train()
                optimizer.zero_grad(set_to_none=True)
                run_loss, run_bce, run_dl, n_seen = 0.0, 0.0, 0.0, 0

                for step_idx, batch in enumerate(tr_loader, start=1):
                    x = batch["image"].to(device, non_blocking=True)
                    y = batch["mask"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda" and bool(tcfg["amp"]))):
                        logits = model(x)
                    raw_loss, raw_bce, raw_dl = criterion.forward_with_components(logits, y)
                    if not torch.isfinite(raw_loss):
                        raise RuntimeError(f"Non-finite training loss at epoch {epoch}, step {step_idx}!")
                    window_start = (step_idx - 1) // accum_steps * accum_steps
                    window_size = min(accum_steps, len(tr_loader) - window_start)
                    loss = raw_loss / window_size
                    scaler.scale(loss).backward()

                    bs = x.size(0)
                    run_loss += float(raw_loss.item()) * bs
                    run_bce += float(raw_bce.item()) * bs
                    run_dl += float(raw_dl.item()) * bs
                    n_seen += bs

                    if step_idx % accum_steps == 0 or step_idx == len(tr_loader):
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(tcfg["grad_clip_norm"]))
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)

                scheduler.step()
                val_m = evaluate_loader_224(model, va_loader, criterion, device, threshold=default_tau)
                rec = {
                    "epoch": epoch,
                    "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
                    "train_loss": round(run_loss / max(n_seen, 1), 6),
                    "train_bce": round(run_bce / max(n_seen, 1), 6),
                    "train_dice_loss": round(run_dl / max(n_seen, 1), 6),
                    **val_m,
                    "epoch_sec": round(time.perf_counter() - ep_t0, 2),
                }
                history.append(rec)

                improved = val_m["val_tumor_dice"] > best_dice
                if improved:
                    best_dice = val_m["val_tumor_dice"]
                    best_epoch = epoch
                    no_improve = 0
                    torch.save(
                        {
                            "config_fingerprint": fingerprint({**seg_cfg, "preprocess": default_cfg["preprocess"]}),
                            "preprocess": default_cfg["preprocess"],
                            "model_name": model.model_name,
                            "encoder_name": model.encoder_name,
                            "decoder_name": model.decoder_name,
                            "epoch": epoch,
                            "val_tumor_dice_224": best_dice,
                            "default_threshold": default_tau,
                            "seed": seed,
                            "state_dict": model.state_dict(),
                        },
                        ckpt_path,
                    )
                else:
                    no_improve += 1

                print(
                    f"  [Seg ResNet50-UNet] Ep {epoch:02d}/{epochs:02d} | tr_loss={rec['train_loss']:.4f} | "
                    f"val_loss={rec['val_loss']:.4f} | val_Dice={rec['val_tumor_dice']:.4f} | "
                    f"val_IoU={rec['val_tumor_iou']:.4f} | {rec['epoch_sec']:.1f}s{' *' if improved else ''}",
                    flush=True,
                )
                if no_improve >= patience:
                    break
            break  # Hoàn tất không OOM
        except torch.cuda.OutOfMemoryError:
            del model, optimizer, scaler, tr_loader, va_loader
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            attempt += 1
            if attempt > max_retries or micro_bs <= 4:
                raise RuntimeError(f"CUDA OOM vượt quá {max_retries} lần thử khắc phục (micro_batch={micro_bs})")
            micro_bs = micro_bs // 2
            accum_steps = eff_bs // micro_bs
            print(f"[OOM RECOVERY #{attempt}] Giảm micro_batch={micro_bs}, accum_steps={accum_steps} (Effective BS={eff_bs})", flush=True)

    train_sec = round(time.perf_counter() - t0, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 4) if device.type == "cuda" else 0.0
    assert peak_vram_gb < vram_limit, f"VRAM huấn luyện vượt ngưỡng an toàn: {peak_vram_gb} >= {vram_limit} GB"

    history_df = pd.DataFrame(history)
    history_df.to_csv(out_dir / "history.csv", index=False)

    # Nạp best checkpoint & đánh giá trên Validation (hệ tọa độ ảnh gốc 512x512) + quét ngưỡng [0.35, 0.65]
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    probs_orig, gts_orig, latency_ms = predict_val_original_coords(model, val_df, default_cfg, device)

    sw = seg_cfg["threshold_sweep"]
    best_t, sweep_df = sweep_thresholds(probs_orig, gts_orig, val_df, t_min=float(sw["min"]), t_max=float(sw["max"]), step=float(sw["step"]))
    sweep_df.to_csv(out_dir / "threshold_sweep.csv", index=False)

    val_summary_best, per_img_df = evaluate_probs_at_threshold(probs_orig, gts_orig, val_df, threshold=best_t, compute_hd=True)
    val_summary_default, _ = evaluate_probs_at_threshold(probs_orig, gts_orig, val_df, threshold=default_tau, compute_hd=True)
    per_img_df.to_csv(out_dir / "val_per_image.csv", index=False)

    # Theo từng loại u
    per_class = (
        per_img_df.groupby("class_label")
        .agg(
            n_images=("image_id", "count"),
            dice_mean=("dice", "mean"),
            dice_std=("dice", "std"),
            iou_mean=("iou", "mean"),
            iou_std=("iou", "std"),
            hd95_px_mean=("hd95_px", "mean"),
            hd95_px_median=("hd95_px", "median"),
            empty_pred_count=("pred_empty", "sum"),
        )
        .reset_index()
    )
    per_class.to_csv(out_dir / "val_per_class.csv", index=False)

    # Theo từng PID
    per_pid = (
        per_img_df.groupby(["patient_or_cluster_id", "class_label"])
        .agg(
            n_images=("image_id", "count"),
            dice_mean=("dice", "mean"),
            iou_mean=("iou", "mean"),
            hd95_px_mean=("hd95_px", "mean"),
            empty_pred_count=("pred_empty", "sum"),
        )
        .reset_index()
    )
    per_pid.to_csv(out_dir / "val_per_pid.csv", index=False)

    # Xuất biểu đồ & ca tốt/trung bình/kém
    make_seg_plots(history_df, sweep_df, best_t, per_img_df, val_df, probs_orig, gts_orig, out_dir / "figures")

    # Kiểm tra toàn vẹn sau huấn luyện
    manifest_sha_after = verify_manifest_sha256(Path(default_cfg["paths"]["manifest"]))
    lock_after = verify_lock(yaml.safe_load(LOCKED_MORPH_CFG.read_text(encoding="utf-8")))
    assert manifest_sha_after == data_info["manifest_sha256"]
    assert lock_after == lock_before

    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    summary = {
        "model_name": model.model_name,
        "encoder_name": model.encoder_name,
        "decoder_name": model.decoder_name,
        "params": params_info,
        "seed": seed,
        "effective_batch_size": eff_bs,
        "final_micro_batch": micro_bs,
        "final_accum_steps": accum_steps,
        "oom_retries_used": attempt,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "best_val_tumor_dice_224_at_050": best_dice,
        "train_time_sec": train_sec,
        "peak_vram_gb": peak_vram_gb,
        "inference_latency_bs1_median_ms": latency_ms,
        "selected_threshold": best_t,
        "val_metrics_at_default_050_orig_coords": val_summary_default,
        "val_metrics_at_selected_threshold_orig_coords": val_summary_best,
        "val_patient_macro_dice": round(float(per_pid["dice_mean"].mean()), 6),
        "val_patient_macro_iou": round(float(per_pid["iou_mean"].mean()), 6),
        "hd95_unit": "pixel (original 512x512 coordinates)",
        "hd95_empty_mask_rule": "both_empty=0.0px; one_empty=NaN (excluded from mean/median and counted in hd95_undefined_empty_pred)",
        "checkpoint_sha256": ckpt_sha,
        "manifest_sha256": manifest_sha_after,
        "morphology_lock_version": lock_after["version"],
        "test_locked": True,
        "git_commit": get_git_commit(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    del model, optimizer, scaler, tr_loader, va_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("\n=== HOÀN TẤT HUẤN LUYỆN SEGMENTATION BASELINE (ResNet-50 + U-Net) ===", flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--seg-config", default=str(DEFAULT_SEG_CFG))
    ap.add_argument("--mode", choices=["smoke", "train"], required=True)
    args = ap.parse_args()

    default_cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    seg_cfg = yaml.safe_load(Path(args.seg_config).read_text(encoding="utf-8"))
    if args.mode == "smoke":
        run_smoke_test(default_cfg, seg_cfg)
    else:
        train_full(default_cfg, seg_cfg)


if __name__ == "__main__":
    main()

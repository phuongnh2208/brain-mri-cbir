"""Dataset và DataLoader đọc từ master_manifest.csv cho Phân lớp (Tác vụ A) và Phân đoạn (Tác vụ B)."""
from __future__ import annotations

import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from torch.utils.data import DataLoader, Dataset


def get_transforms(cfg: dict, is_train: bool = True, norm_mode: str = "imagenet") -> A.Compose:
    """Tạo pipeline tiền xử lý & tăng cường dữ liệu bảo toàn giải phẫu (cấm VerticalFlip)."""
    prep = cfg["preprocess"]
    aug = prep["augment"]
    assert aug.get("vertical_flip", False) is False, "Quy tắc y khoa: CẤM bật VerticalFlip trên ảnh MRI não!"

    size = int(prep["image_size"])
    norm = prep["normalize"][norm_mode]
    ops: list[A.BasicTransform] = [A.Resize(size, size, interpolation=cv2.INTER_AREA)]

    if is_train:
        rot = float(aug.get("rotate_deg", 15))
        ss = float(aug.get("shift_scale", 0.05))
        ops.extend([
            A.HorizontalFlip(p=float(aug.get("hflip_p", 0.5))),
            A.Affine(
                scale=(1.0 - ss, 1.0 + ss),
                translate_percent=(-ss, ss),
                rotate=(-rot, rot),
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=0,
                p=0.7,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.10, contrast_limit=0.10, p=0.5),
            A.GaussNoise(std_range=(0.01, 0.03), p=0.25),
        ])

    ops.extend([
        A.Normalize(mean=tuple(norm["mean"]), std=tuple(norm["std"]), max_pixel_value=255.0),
        ToTensorV2(),
    ])
    return A.Compose(ops)


class BrainMRIDataset(Dataset):
    """Dataset chuẩn đọc PNG 8-bit từ master_manifest.csv."""

    def __init__(self, df: pd.DataFrame, transform: A.Compose, task: str = "cls") -> None:
        assert task in ("cls", "seg"), f"task không hợp lệ: {task}"
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.task = task

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, object]:
        r = self.df.iloc[idx]
        img_gray = cv2.imread(str(r["image_path"]), cv2.IMREAD_GRAYSCALE)
        if img_gray is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {r['image_path']}")
        img_rgb = np.stack([img_gray, img_gray, img_gray], axis=-1)

        if self.task == "seg":
            mpath = str(r["mask_path"])
            if mpath and Path(mpath).exists():
                msk = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)
                msk_bin = (msk > 127).astype(np.uint8)
            else:
                msk_bin = np.zeros_like(img_gray, dtype=np.uint8)
            aug = self.transform(image=img_rgb, mask=msk_bin)
            mask_t = aug["mask"].unsqueeze(0).float()
            return {
                "image": aug["image"],
                "mask": mask_t,
                "label": int(r["label_id"]),
                "is_empty_mask": bool(str(r["is_empty_mask"]).lower() == "true"),
                "image_id": str(r["image_id"]),
                "pid": str(r["patient_or_cluster_id"]),
            }

        aug = self.transform(image=img_rgb)
        return {
            "image": aug["image"],
            "label": int(r["label_id"]),
            "image_id": str(r["image_id"]),
            "pid": str(r["patient_or_cluster_id"]),
        }


def _seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def prepare_splits_df(
    cfg: dict,
    source: str = "figshare",
    split_col: str = "split",
    fold: int | None = None,
    random_split_leakage_control: bool = False,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Tách DataFrame train / val / test từ master_manifest.csv kèm kiểm tra assert chống rò rỉ."""
    manifest_path = Path(cfg["paths"]["manifest"])
    df = pd.read_csv(manifest_path, keep_default_na=False)
    df["label_id"] = df["label_id"].astype(int)
    df["fold5"] = df["fold5"].astype(int)

    assert source in ("figshare", "brisc2025"), f"Chỉ huấn luyện trên figshare hoặc brisc2025, nhận: {source}"
    sub = df[df["source_dataset"] == source].copy()

    if random_split_leakage_control:
        # CHỈ DÙNG CHO THÍ NGHIỆM ĐỐI CHỨNG RÒ RỈ (chia ngẫu nhiên theo ảnh, bỏ qua PID)
        assert source == "figshare", "Thí nghiệm đối chứng rò rỉ chỉ định nghĩa trên Figshare!"
        clean = sub[sub[split_col].isin(["train", "val", "test"])].reset_index(drop=True)
        ratios = cfg["split"]["ratios"]
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=ratios["test"], random_state=seed)
        tr_val_idx, te_idx = next(sss1.split(clean, clean["label_id"]))
        tr_val = clean.iloc[tr_val_idx].reset_index(drop=True)
        test_df = clean.iloc[te_idx].reset_index(drop=True)

        val_rel = ratios["val"] / (ratios["train"] + ratios["val"])
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_rel, random_state=seed)
        tr_idx, va_idx = next(sss2.split(tr_val, tr_val["label_id"]))
        train_df = tr_val.iloc[tr_idx].reset_index(drop=True)
        val_df = tr_val.iloc[va_idx].reset_index(drop=True)

        tr_p = set(train_df["patient_or_cluster_id"])
        te_p = set(test_df["patient_or_cluster_id"])
        leaked_pids = tr_p & te_p
        leaked_test_imgs = int(test_df["patient_or_cluster_id"].isin(leaked_pids).sum())
        info = {
            "split_mode": "random_split_leakage_control",
            "train_samples": len(train_df),
            "val_samples": len(val_df),
            "test_samples": len(test_df),
            "leaked_pids_train_test": len(leaked_pids),
            "leaked_test_images": leaked_test_imgs,
            "leaked_test_images_pct": round(100.0 * leaked_test_imgs / len(test_df), 2),
        }
        return train_df, val_df, test_df, info

    if fold is not None:
        # Kiểm chứng chéo 5-fold theo PID trên Figshare: fold k làm test, 4 fold còn lại tách ~85/15 theo PID làm train/val
        assert source == "figshare" and 0 <= fold < 5, "5-fold CV yêu cầu source='figshare' và fold in 0..4"
        clean = sub[sub["fold5"] >= 0].reset_index(drop=True)
        test_df = clean[clean["fold5"] == fold].reset_index(drop=True)
        rem = clean[clean["fold5"] != fold].reset_index(drop=True)
        sgkf_val = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed + fold)
        tr_idx, va_idx = next(sgkf_val.split(rem, rem["label_id"], rem["patient_or_cluster_id"]))
        train_df = rem.iloc[tr_idx].reset_index(drop=True)
        val_df = rem.iloc[va_idx].reset_index(drop=True)
        mode_name = f"cv5_fold{fold}"
    else:
        train_df = sub[sub[split_col] == "train"].reset_index(drop=True)
        val_df = sub[sub[split_col] == "val"].reset_index(drop=True)
        test_df = sub[sub[split_col] == "test"].reset_index(drop=True)
        mode_name = f"patient_disjoint_{split_col}"

    # Chốt kiểm tra tự động bắt buộc theo mri_thesis_rules.md
    train_pids = set(train_df["patient_or_cluster_id"])
    val_pids = set(val_df["patient_or_cluster_id"])
    test_pids = set(test_df["patient_or_cluster_id"])
    assert not (train_pids & val_pids) and not (train_pids & test_pids) and not (val_pids & test_pids), (
        f"PHÁT HIỆN RÒ RỈ PID trên {source} ({mode_name})!"
    )

    info = {
        "split_mode": mode_name,
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "test_samples": len(test_df),
        "train_pids": len(train_pids),
        "val_pids": len(val_pids),
        "test_pids": len(test_pids),
    }
    return train_df, val_df, test_df, info


def build_dataloaders(
    cfg: dict,
    source: str = "figshare",
    split_col: str = "split",
    fold: int | None = None,
    random_split_leakage_control: bool = False,
    norm_mode: str = "imagenet",
    batch_size: int = 16,
    task: str = "cls",
    seed: int = 42,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader, DataLoader, dict]:
    """Khởi tạo bộ 3 DataLoader (train, val, test) tất định theo seed."""
    train_df, val_df, test_df, info = prepare_splits_df(
        cfg=cfg,
        source=source,
        split_col=split_col,
        fold=fold,
        random_split_leakage_control=random_split_leakage_control,
        seed=seed,
    )
    tf_train = get_transforms(cfg, is_train=True, norm_mode=norm_mode)
    tf_eval = get_transforms(cfg, is_train=False, norm_mode=norm_mode)

    ds_train = BrainMRIDataset(train_df, tf_train, task=task)
    ds_val = BrainMRIDataset(val_df, tf_eval, task=task)
    ds_test = BrainMRIDataset(test_df, tf_eval, task=task)

    gen = torch.Generator()
    gen.manual_seed(seed)
    pw = num_workers > 0

    train_loader = DataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=pw,
        worker_init_fn=_seed_worker,
        generator=gen,
        drop_last=False,
    )
    val_loader = DataLoader(
        ds_val,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=pw,
    )
    test_loader = DataLoader(
        ds_test,
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=pw,
    )
    info["train_labels"] = train_df["label_id"].tolist()
    return train_loader, val_loader, test_loader, info

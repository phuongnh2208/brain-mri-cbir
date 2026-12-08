"""Unit test kiểm chứng BrainMRIDataset, DataLoader, cấm VerticalFlip và chống rò rỉ PID."""
from __future__ import annotations

import sys
from pathlib import Path

import albumentations as A
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.dataset import build_dataloaders, get_transforms, prepare_splits_df  # noqa: E402


def main() -> None:
    cfg = yaml.safe_load(open("configs/default.yaml", encoding="utf-8"))

    # 1. Kiểm tra không tồn tại VerticalFlip trong pipeline tăng cường
    tf = get_transforms(cfg, is_train=True, norm_mode="imagenet")
    for op in tf.transforms:
        assert not isinstance(op, A.VerticalFlip), "Phát hiện VerticalFlip bị cấm trong pipeline!"
    print("[1/4] Kiểm tra cấm VerticalFlip: OK")

    # 2. Kiểm tra tách biệt PID tuyệt đối trên split chuẩn 70/15/15 và cả 5 folds
    tr, va, te, info = prepare_splits_df(cfg, source="figshare", seed=42)
    print(f"[2/4] Split chuẩn Figshare: {info}")
    for k in range(5):
        prepare_splits_df(cfg, source="figshare", fold=k, seed=42)
    prepare_splits_df(cfg, source="brisc2025", split_col="split_2b", seed=42)
    print("      Kiểm tra assert 0% rò rỉ cho 5 folds Figshare & BRISC split_2b: OK")

    # 3. Kiểm tra chế độ đối chứng rò rỉ random_split_leakage_control
    _, _, _, leak_info = prepare_splits_df(cfg, source="figshare", random_split_leakage_control=True, seed=42)
    assert leak_info["leaked_pids_train_test"] > 100, "Random split phải phản ánh sự chồng lấn bệnh nhân!"
    print(f"[3/4] Đối chứng random_split ghi nhận rò rỉ đúng kỳ vọng: {leak_info}")

    # 4. Kiểm tra shape tensor cho cả Tác vụ A (cls) và Tác vụ B (seg) + tính tất định seed
    tr_l1, _, _, _ = build_dataloaders(cfg, source="figshare", batch_size=8, task="cls", seed=42, num_workers=0)
    tr_l2, _, _, _ = build_dataloaders(cfg, source="figshare", batch_size=8, task="cls", seed=42, num_workers=0)
    b1 = next(iter(tr_l1))
    b2 = next(iter(tr_l2))
    assert b1["image"].shape == (8, 3, 224, 224) and b1["image"].dtype == torch.float32
    assert b1["image_id"] == b2["image_id"], "Thứ tự shuffle không tất định theo seed!"

    seg_l, _, _, _ = build_dataloaders(cfg, source="figshare", batch_size=4, task="seg", seed=42, num_workers=0)
    bs = next(iter(seg_l))
    assert bs["image"].shape == (4, 3, 224, 224) and bs["mask"].shape == (4, 1, 224, 224)
    print("[4/4] Kiểm tra tensor shape (cls & seg) và tính tất định theo seed: OK")


if __name__ == "__main__":
    main()

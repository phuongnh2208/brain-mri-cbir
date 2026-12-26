"""Unit tests bắt buộc cho Segmentation Baseline (ResNet-50 + U-Net)."""
from __future__ import annotations

from pathlib import Path
import unittest

import numpy as np
import torch
import yaml

from data.dataset import get_transforms
from models.segmenters import build_segmenter
from train.losses_seg import BCEDiceLoss
from train.metrics_seg import (
    compute_dice_iou,
    compute_hd95,
    restore_mask_to_original,
    restore_prob_to_original,
)
from train.train_seg import load_figshare_seg_splits


class TestSegmentationBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.default_cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
        cls.seg_cfg = yaml.safe_load(Path("configs/segmentation.yaml").read_text(encoding="utf-8"))

    def test_01_segmenter_io_shape_and_gradient_flow(self) -> None:
        """Kiểm tra input/output shape (B, 1, 224, 224) và dòng chảy gradient đầy đủ."""
        model = build_segmenter("resnet50_unet", self.seg_cfg, pretrained=False).train()
        x = torch.randn(2, 3, 224, 224)
        y = (torch.rand(2, 1, 224, 224) > 0.7).float()
        logits = model(x)
        self.assertEqual(tuple(logits.shape), (2, 1, 224, 224))
        self.assertTrue(torch.isfinite(logits).all())

        loss = BCEDiceLoss()(logits, y)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad]
        self.assertTrue(any(g is not None and g.abs().sum().item() > 0 for g in grads))
        self.assertTrue(all(g is None or torch.isfinite(g).all() for g in grads))

    def test_02_bce_dice_loss_exact_and_fp16_safe(self) -> None:
        """Kiểm tra BCE + Soft Dice hữu hạn, đúng công thức và xử lý mask/dự đoán rỗng."""
        crit = BCEDiceLoss(bce_weight=1.0, dice_weight=1.0, batch_level=True, eps=1e-6)

        # Trường hợp khớp gần hoàn hảo
        logits_hi = torch.full((2, 1, 16, 16), 10.0)
        targets_one = torch.ones((2, 1, 16, 16))
        tot, bce, dl = crit.forward_with_components(logits_hi, targets_one)
        self.assertTrue(torch.isfinite(tot))
        self.assertLess(float(bce), 1e-4)
        self.assertLess(float(dl), 1e-4)

        # Trường hợp cả target và pred đều gần rỗng (không chia 0 / NaN)
        logits_lo = torch.full((2, 1, 16, 16), -10.0)
        targets_zero = torch.zeros((2, 1, 16, 16))
        tot_empty = crit(logits_lo, targets_zero)
        self.assertTrue(torch.isfinite(tot_empty))

        # Kiểm tra ép FP32 khi đầu vào FP16
        tot_fp16 = crit(logits_hi.half(), targets_one.half())
        self.assertEqual(tot_fp16.dtype, torch.float32)
        self.assertTrue(torch.isfinite(tot_fp16))

    def test_03_synthetic_dice_iou_and_empty_cases(self) -> None:
        """Kiểm tra Dice & IoU trên các trường hợp tổng hợp có kết quả giải tích biết trước."""
        gt = np.zeros((20, 20), dtype=np.uint8)
        gt[5:15, 5:15] = 1  # diện tích = 100
        pr = np.zeros((20, 20), dtype=np.uint8)
        pr[5:15, 10:20] = 1  # diện tích = 100, giao = 50, hợp = 150

        dice, iou = compute_dice_iou(pr, gt)
        self.assertAlmostEqual(dice, 2 * 50 / (100 + 100), places=6)
        self.assertAlmostEqual(iou, 50 / 150, places=6)

        # Cả hai giống hệt
        self.assertEqual(compute_dice_iou(gt, gt), (1.0, 1.0))
        # Cả hai rỗng
        empty = np.zeros((20, 20), dtype=np.uint8)
        self.assertEqual(compute_dice_iou(empty, empty), (1.0, 1.0))
        # Một bên rỗng
        self.assertEqual(compute_dice_iou(empty, gt), (0.0, 0.0))
        self.assertEqual(compute_dice_iou(gt, empty), (0.0, 0.0))

    def test_04_synthetic_hd95(self) -> None:
        """Kiểm tra HD95 (đơn vị pixel) trên mask tổng hợp dịch chuyển biết trước & mask rỗng."""
        gt = np.zeros((40, 40), dtype=np.uint8)
        gt[10:20, 10:20] = 1
        # Trùng khớp hoàn toàn -> HD95 = 0.0 px
        self.assertAlmostEqual(compute_hd95(gt, gt), 0.0, places=6)

        # Dịch sang phải đúng 3 pixel -> khoảng cách biên tối đa = 3.0 px
        pr = np.zeros((40, 40), dtype=np.uint8)
        pr[10:20, 13:23] = 1
        hd = compute_hd95(pr, gt)
        self.assertTrue(np.isfinite(hd))
        self.assertAlmostEqual(hd, 3.0, places=4)

        # Mask rỗng
        empty = np.zeros((40, 40), dtype=np.uint8)
        self.assertEqual(compute_hd95(empty, empty), 0.0)
        self.assertTrue(np.isnan(compute_hd95(empty, gt)))
        self.assertTrue(np.isnan(compute_hd95(gt, empty)))

    def test_05_image_mask_sync_and_no_vertical_flip(self) -> None:
        """Kiểm tra đồng bộ ảnh-mask qua augmentation, cấm VerticalFlip và mask nhị phân sau resize."""
        tf_train = get_transforms(self.default_cfg, is_train=True, norm_mode="imagenet")
        for t in tf_train.transforms:
            self.assertNotIn("VerticalFlip", type(t).__name__)

        # Tạo ảnh có đúng 1 khối sáng trùng khớp 100% với mask ở góc trên-trái
        img = np.zeros((512, 512, 3), dtype=np.uint8)
        msk = np.zeros((512, 512), dtype=np.uint8)
        img[64:192, 64:192, :] = 255
        msk[64:192, 64:192] = 1

        tf_eval = get_transforms(self.default_cfg, is_train=False, norm_mode="imagenet")
        out = tf_eval(image=img, mask=msk)
        self.assertEqual(tuple(out["image"].shape), (3, 224, 224))
        self.assertEqual(tuple(out["mask"].shape), (224, 224))
        uniq = set(out["mask"].unique().tolist())
        self.assertTrue(uniq.issubset({0, 1}))
        # Kiểm tra tâm khối sáng của ảnh và mask khớp nhau sau transform eval
        img_bright = out["image"][0] > 0.5
        msk_fg = out["mask"] > 0
        inter = int((img_bright & msk_fg).sum().item())
        union = int((img_bright | msk_fg).sum().item())
        self.assertGreater(inter / max(union, 1), 0.90)

    def test_06_restore_mask_to_original_coords(self) -> None:
        """Kiểm tra khôi phục mask và prob map từ 224x224 về hệ tọa độ gốc 512x512."""
        m224 = np.zeros((224, 224), dtype=np.uint8)
        m224[56:168, 56:168] = 1
        m512 = restore_mask_to_original(m224, 512, 512)
        self.assertEqual(m512.shape, (512, 512))
        self.assertTrue(set(np.unique(m512).tolist()).issubset({0, 1}))
        self.assertAlmostEqual(float(m512.mean()), float(m224.mean()), delta=0.01)

        p224 = m224.astype(np.float32) * 0.8 + 0.1
        p512 = restore_prob_to_original(p224, 512, 512)
        self.assertEqual(p512.shape, (512, 512))
        self.assertGreaterEqual(float(p512.min()), 0.0)
        self.assertLessEqual(float(p512.max()), 1.0)

    def test_07_no_pid_leakage_and_test_lock(self) -> None:
        """Kiểm tra không rò rỉ PID/ImageID và cơ chế khóa tập Test."""
        tr_df, va_df, info = load_figshare_seg_splits(
            self.default_cfg, self.seg_cfg, allow_test=False, verify_all_masks=False
        )
        self.assertEqual(len(tr_df), 2151)
        self.assertEqual(len(va_df), 458)
        self.assertEqual(info["pid_overlap"], 0)
        self.assertEqual(info["image_id_overlap"], 0)
        self.assertTrue(info["test_locked"])

        # Khẳng định mở Test bị chặn bằng PermissionError
        with self.assertRaises(PermissionError):
            load_figshare_seg_splits(self.default_cfg, self.seg_cfg, allow_test=True, verify_all_masks=False)


if __name__ == "__main__":
    unittest.main()

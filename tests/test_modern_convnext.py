"""Unit tests cho tích hợp ConvNeXt V2-Tiny và DINOv3 ConvNeXt-Tiny."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import yaml

from cbir.encoders import MODERN_FINETUNED_MAP, MODERN_FROZEN_MAP, load as load_encoder
from cbir.extract import normalize
from cbir.morphology_lock import CFG as MORPH_CFG, MODELS as LOCKED_MODELS
from models.classifiers import MODERN_CONVNEXT_REGISTRY, build_classifier


class TestModernConvNeXt(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
        cls.device = torch.device("cpu")

    def test_registry_and_config_isolation(self) -> None:
        """Đảm bảo model ID riêng biệt và không ghi đè convnext_tiny hiện tại."""
        self.assertIn("convnext_tiny", self.cfg["models"])
        self.assertIn("convnextv2_tiny", self.cfg["models"])
        self.assertIn("convnext_tiny_dinov3", self.cfg["models"])
        self.assertNotIn("convnext_tiny", MODERN_CONVNEXT_REGISTRY)
        self.assertEqual(
            MODERN_CONVNEXT_REGISTRY["convnextv2_tiny"]["timm_id"],
            "convnextv2_tiny.fcmae_ft_in1k",
        )
        self.assertEqual(
            MODERN_CONVNEXT_REGISTRY["convnext_tiny_dinov3"]["timm_id"],
            "convnext_tiny.dinov3_lvd1689m",
        )
        for name in ("convnextv2_tiny", "convnext_tiny_dinov3"):
            mcfg = self.cfg["models"][name]["cls"]
            self.assertEqual(
                int(mcfg["micro_batch"]) * int(mcfg["accum_steps"]),
                int(self.cfg["train"]["effective_batch_size"]),
            )

    def test_locked_protocol_4421_untouched(self) -> None:
        """Protocol 4.4.2.1 đã khóa và danh sách 5 encoder gốc trong retrieval.yaml không bị sửa."""
        retrieval_cfg = yaml.safe_load(Path("configs/retrieval.yaml").read_text(encoding="utf-8"))
        self.assertEqual(retrieval_cfg["models"], LOCKED_MODELS)
        morph_cfg = yaml.safe_load(MORPH_CFG.read_text(encoding="utf-8"))
        self.assertEqual(morph_cfg["version"], "4.4.2.1-v1")
        modern_morph = yaml.safe_load(Path("configs/morphology_modern.yaml").read_text(encoding="utf-8"))
        self.assertNotEqual(modern_morph["version"], morph_cfg["version"])
        self.assertNotEqual(modern_morph["output"], morph_cfg["output"])

    def test_strict_pretrained_failure_no_silent_fallback(self) -> None:
        """Nếu không tải được pretrained weights, phải báo RuntimeError rõ ràng, không fallback random."""
        with patch("models.classifiers.timm.create_model", side_effect=OSError("simulated hub offline")):
            for name in ("convnextv2_tiny", "convnext_tiny_dinov3"):
                with self.assertRaisesRegex(RuntimeError, "Không thể tải trọng số pretrained"):
                    build_classifier(name, num_classes=3, cfg=self.cfg, pretrained=True)

    def test_classifier_forward_backward_and_embeddings(self) -> None:
        """Kiểm tra forward, backward, gradient flow, kích thước embedding 768, tính hữu hạn và chuẩn hóa L2."""
        x = torch.randn(2, 3, 224, 224)
        y = torch.tensor([0, 2], dtype=torch.long)

        for name in ("convnextv2_tiny", "convnext_tiny_dinov3"):
            model = build_classifier(name, num_classes=3, cfg=self.cfg, pretrained=False)
            self.assertEqual(model.embed_dim, 768)
            self.assertEqual(model.norm_mode, "imagenet")

            # Forward + Backward
            model.train()
            logits = model(x)
            self.assertEqual(tuple(logits.shape), (2, 3))
            self.assertTrue(torch.isfinite(logits).all())

            loss = torch.nn.CrossEntropyLoss()(logits, y)
            loss.backward()
            trainable = [p for p in model.parameters() if p.requires_grad]
            self.assertTrue(len(trainable) > 0)
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable))

            # Feature extraction + L2 normalization
            model.eval()
            with torch.inference_mode():
                emb_raw = model.extract_features(x, l2_normalize=False)
                emb_l2 = model.extract_features(x, l2_normalize=True)
            self.assertEqual(tuple(emb_raw.shape), (2, 768))
            self.assertEqual(tuple(emb_l2.shape), (2, 768))
            self.assertTrue(torch.isfinite(emb_raw).all())
            self.assertTrue(torch.isfinite(emb_l2).all())
            norms = torch.linalg.norm(emb_l2, dim=-1).numpy()
            np.testing.assert_allclose(norms, np.ones(2, dtype=np.float32), atol=1e-5)

    def test_frozen_cbir_encoders_pretrained_and_preprocess(self) -> None:
        """Xác minh nạp trọng số pretrained thật, tiền xử lý tất định và vector 768d chuẩn L2."""
        rng = np.random.default_rng(42)
        pil_img = Image.fromarray(rng.integers(0, 256, size=(512, 512), dtype=np.uint8), mode="L").convert("RGB")

        for enc_name, base_name in MODERN_FROZEN_MAP.items():
            forward, preprocess, info = load_encoder(enc_name, self.device, self.cfg)
            self.assertEqual(info["name"], enc_name)
            expected_id = (
                str(MODERN_CONVNEXT_REGISTRY[base_name]["timm_id"])
                if base_name in MODERN_CONVNEXT_REGISTRY
                else base_name
            )
            self.assertIn(expected_id, info["source"])
            self.assertEqual(info["precision"], "fp32")
            self.assertEqual(len(info["weights"]), 64)

            t1 = preprocess(pil_img)
            t2 = preprocess(pil_img)
            self.assertEqual(tuple(t1.shape), (3, 224, 224))
            self.assertTrue(torch.equal(t1, t2))

            with torch.inference_mode():
                raw = forward(t1.unsqueeze(0)).float().cpu().numpy()
            vec = normalize(raw)
            self.assertEqual(vec.shape, (1, 768))
            self.assertTrue(np.isfinite(vec).all())
            np.testing.assert_allclose(np.linalg.norm(vec, axis=1), [1.0], atol=1e-5)

    def test_finetuned_cbir_encoder_loading_and_guards(self) -> None:
        """Kiểm tra nạp checkpoint fine-tune, từ chối thiếu checkpoint và sai model_name."""
        for enc_name in MODERN_FINETUNED_MAP:
            with self.assertRaises(FileNotFoundError):
                load_encoder(enc_name, self.device, self.cfg)

        with TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            snap = tmp_dir / "config_snapshot.yaml"
            snap.write_text(yaml.safe_dump(self.cfg), encoding="utf-8")

            # Tạo checkpoint giả đúng cấu trúc cho convnext_tiny_dinov3
            model = build_classifier("convnext_tiny_dinov3", num_classes=3, cfg=self.cfg, pretrained=False)
            ckpt = tmp_dir / "best_model.pt"
            torch.save(
                {
                    "model_name": "convnext_tiny_dinov3",
                    "num_classes": 3,
                    "class_names": ["glioma", "meningioma", "pituitary"],
                    "epoch": 1,
                    "val_macro_f1": 0.9,
                    "state_dict": model.state_dict(),
                },
                ckpt,
            )

            # Sai encoder ID đối với checkpoint phải báo ValueError
            with self.assertRaises(ValueError):
                load_encoder("convnextv2_tiny_ft", self.device, self.cfg, checkpoint_path=str(ckpt))

            # Đúng encoder ID phải nạp sạch và trích xuất vector 768d hữu hạn
            forward, preprocess, info = load_encoder(
                "convnext_tiny_dinov3_ft", self.device, self.cfg, checkpoint_path=str(ckpt)
            )
            self.assertEqual(info["name"], "convnext_tiny_dinov3_ft")
            pil_img = Image.fromarray(np.full((512, 512), 128, dtype=np.uint8), mode="L").convert("RGB")
            t = preprocess(pil_img)
            self.assertEqual(tuple(t.shape), (3, 224, 224))
            with torch.inference_mode():
                vec = normalize(forward(t.unsqueeze(0)).float().cpu().numpy())
            self.assertEqual(vec.shape, (1, 768))
            self.assertTrue(np.isfinite(vec).all())


if __name__ == "__main__":
    unittest.main()

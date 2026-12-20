# GRADCAM_RUNBOOK — chạy lại Grad-CAM++ (Cập nhật Giai đoạn 3.1)

Chạy trong PowerShell từ gốc repo (đã sửa `cv2.imdecode(np.fromfile(...))` trong `train/xai.py` nên an toàn với đường dẫn tiếng Việt).

```powershell
cd "d:\Khóa luận tốt nghiệp\brain-mri-cbir"
$env:PYTHONIOENCODING = "utf-8"
$PY = ".\.venv\Scripts\python.exe"
$R = "outputs/cls/resnet50_figshare_split_s42_main_20261206_161346"
$C = "outputs/cls/convnext_tiny_figshare_split_s42_20261212_204319"
$S = "outputs/cls/swin_tiny_figshare_split_s42_20261212_210040"

# 1) Smoke / unit test (phải in 3 dòng [PASS])
& $PY tests/test_xai_gradcampp.py

# 2) Chẩn đoán trên 18 ảnh Validation (legacy vs corrected, xuất val_diagnostics_summary.csv)
& $PY train/xai_diagnose.py

# 3) Đánh giá đối chiếu đầy đủ Legacy vs Corrected trên 455 ảnh Test + kiểm tra forward + vẽ hình đối chiếu
& $PY train/stage3_gradcam_eval_test.py

# 4) (Tùy chọn) Chạy trực tiếp train/xai.py cho từng cấu hình
& $PY train/xai.py --run_dirs $R $C $S --legacy-targets --out outputs/thesis_experiments/03_scientific_review/gradcam_legacy
& $PY train/xai.py --run_dirs $R $C $S --out outputs/thesis_experiments/03_scientific_review/gradcam_corrected
```

Lưu ý:
- Kết quả cũ GĐ2 giữ nguyên tại `outputs/cls/log_gradcampp.txt` và `docs/figures/w4/`.
- Thay đổi code tại `train/xai.py`: `GradCAMPlusPlus(model, legacy_targets=...)` explicit + context manager (`__enter__`/`__exit__`), `ln_sigma_detach_hook` cho ConvNeXt `head.norm` (chỉ bật khi `legacy_targets=False`), Swin `backbone.norm` (khi `legacy_targets=False`), `cv2.imdecode(np.fromfile(...))`.

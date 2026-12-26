# BÁO CÁO BÀN GIAO THỰC NGHIỆM QUA ĐÊM — BRAIN MRI CBIR

- **Thời gian thực thi:** `2026-12-26 00:10 – 01:16` (~`1 giờ 06 phút`, nằm sâu trong ngân sách 7–8 giờ)
- **Phần cứng:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`Torch 2.5.1+cu121`, `SMP 0.6.0`, `SciPy 1.15.3`)
- **Nguyên tắc tuân thủ:** Không sửa `master_manifest.csv`, không mở tập Test, không sửa `best_config.json` / Optuna DB v1.1, không ghi đè kết quả cũ, không huấn luyện đồng thời nhiều mô hình, không commit/push Git.

---

## 1. Tóm tắt Nhiệm vụ

Toàn bộ 4 nhiệm vụ trong phạm vi thực nghiệm qua đêm đều đã được triển khai, kiểm thử, chạy thực tế trên GPU RTX 3050 và xác minh tính toàn vẹn:
1. **Nhiệm vụ 1 — Retrain đối chứng DINOv3 Trial 3 & Kiểm toán HPO:** Đọc nguyên bản siêu tham số chưa làm tròn của Trial 3 từ Optuna DB (read-only), huấn luyện lại độc lập trên Figshare Train (`2.151` ảnh / `162` PID), đánh giá Global & Morphological Retrieval trên Official Validation (`458` ảnh / `34` PID) so với **ConvNeXt V1** và **DINOv3 D1** (Trial 0 giữ nguyên là người thắng chính thức v1.1), chạy checker toàn vẹn **PASS**, và hoàn tất kiểm toán Optuna intermediate values giải thích chính xác nguyên nhân Trial 4–9 bị prune ở epoch 6.
2. **Nhiệm vụ 2 — Triển khai & Kiểm thử Segmentation Baseline (`ResNet-50 + U-Net`):** Xây dựng đầy đủ các module phân đoạn (`models/segmenters.py`, `train/losses_seg.py`, `train/metrics_seg.py`, `train/train_seg.py`, `train/predict_seg.py`, `configs/segmentation.yaml`, `tests/test_segmentation.py`), đạt **7/7 unit tests PASS** và **GPU smoke test PASS**.
3. **Nhiệm vụ 3 — Huấn luyện & Đánh giá Segmentation (`ResNet-50 + U-Net`):** Huấn luyện đầy đủ trên Figshare Train (`2.151`) / Official Validation (`458`), kiểm tra `2.609/2.609` mask gốc, quét ngưỡng `τ ∈ [0.35, 0.65]` trên Validation, xuất đầy đủ chỉ số (Dice, IoU, HD95 theo pixel, per-class, per-PID, latency, VRAM) và biểu đồ + ví dụ tốt/trung bình/kém.
4. **Nhiệm vụ 4 — Xuất Dự đoán Phân đoạn & Thiết kế ROI / Oracle Study:** Xuất dự đoán Train (`2.151`, gắn nhãn tường minh `in_sample = True`) và Validation (`458`, `in_sample = False`) ở hệ tọa độ ảnh gốc `512×512`, cùng 2 tài liệu thiết kế giao thức `ROI_RETRIEVAL_PROTOCOL.md` và `ORACLE_FUSION_STUDY_DESIGN.md` (chưa chạy hàng loạt ROI Retrieval và chưa huấn luyện Adaptive Gating theo đúng phạm vi).

---

## 2. Trạng thái Từng Giai đoạn

| Giai đoạn / Nhiệm vụ | Trạng thái | Ghi chú xác minh |
| :--- | :---: | :--- |
| **Nhiệm vụ 1 — Retrain DINOv3 Trial 3 & So sánh 3 Encoder** | **COMPLETED** | Global Checker `OK 2151 458`; Morphology Checker `AUDIT PASS (4.4.3-modern-v1)`; `best_config.json` v1.1 không đổi |
| **Nhiệm vụ 1.5 — Kiểm toán HPO Intermediate Values** | **COMPLETED** | Xác minh trực tiếp từ `optuna_study.db` (read-only); xuất `hpo_pruning_audit.{json,csv}` |
| **Nhiệm vụ 2 — Triển khai Segmentation Baseline + Unit/Smoke Test** | **COMPLETED** | `test_segmentation.py` 7/7 PASS; GPU Smoke Test PASS (`peak_vram = 1.0024 GB`, `reload_diff = 0.0`) |
| **Nhiệm vụ 3 — Huấn luyện & Đánh giá `ResNet-50 + U-Net`** | **COMPLETED** | Best Epoch `24/34`, Val Tumor-Only Dice = `0.7615` (`τ = 0.35`), Peak VRAM = `1.6804 GB`, 0 OOM |
| **Nhiệm vụ 4 — Xuất Dự đoán & Thiết kế ROI / Oracle Study** | **COMPLETED** | Xuất `2.151` Train (`in_sample=True`) + `458` Val (`in_sample=False`) + 2 tài liệu thiết kế |
| **Kiểm tra Toàn vẹn Cuối cùng (Manifest SHA-256 & Lock `4.4.2.1-v1`)** | **COMPLETED** | Manifest SHA-256 khớp 100%; Lock `4.4.2.1-v1` PASS; Test khóa hoàn toàn |

---

## 3. Danh sách File Mới và File Thay đổi

### File mã nguồn & cấu hình mới tạo (chưa commit)
- `train/retrain_dinov3_trial3.py` — Script retrain đối chứng Trial 3, đánh giá 3 encoder, paired cluster bootstrap, vẽ biểu đồ và kiểm toán HPO.
- `configs/segmentation.yaml` — Cấu hình khóa siêu tham số cho `ResNet-50 + U-Net` (`tu-resnet50`).
- `models/segmenters.py` — Factory `build_segmenter("resnet50_unet")` xuất binary logits.
- `train/losses_seg.py` — `BCEDiceLoss` tính bắt buộc ở `FP32` ngoài AMP autocast.
- `train/metrics_seg.py` — Dice, IoU, HD95 (px, quy tắc mask rỗng rõ ràng), threshold sweep và khôi phục mask/prob về tọa độ gốc.
- `train/train_seg.py` — Pipeline kiểm tra dữ liệu + khóa Test + GPU smoke test + huấn luyện đầy đủ (có phục hồi OOM) + biểu đồ.
- `train/predict_seg.py` — Xuất mask nhị phân & probability map 16-bit ở hệ tọa độ gốc `512×512` + metadata thống kê (gắn cờ `in_sample`).
- `tests/test_segmentation.py` — 7 unit tests kiểm tra shape, gradient, FP32 loss, synthetic Dice/IoU/HD95, đồng bộ ảnh-mask, khôi phục tọa độ, không rò rỉ PID và khóa Test.
- `OVERNIGHT_EXPERIMENT_REPORT.md` — Báo cáo bàn giao hiện tại.

### File mã nguồn đã chỉnh sửa
- `cbir/encoders.py` — Đăng ký thêm `convnext_tiny_dinov3_trial3` trong `MODERN_FINETUNED_MAP` (+1 dòng).
- `EXPERIMENT_PROGRESS.md` — Bổ sung nhật ký kết quả thực nghiệm qua đêm.

### Thư mục đầu ra thực nghiệm mới tạo (`outputs/`, gitignored)
- `outputs/thesis_experiments/dinov3_hpo/trial3_confirmatory/` (checkpoint, `config_snapshot.yaml`, `trial3_params_snapshot.json`, `hpo_pruning_audit.{json,csv}`, `global_retrieval/val/`, `morphology/4.4.3-modern-v1/validation/`, `comparison_3encoders.{csv,json}`, `paired_bootstrap_3encoders.csv`, `figures/`, `trial3_confirmatory_report_vi.md`, `retrain_trial3.log`).
- `outputs/thesis_experiments/04_5_segmentation/resnet50_unet/` (`best_model.pt`, `config_snapshot.yaml`, `data_integrity.json`, `history.csv`, `threshold_sweep.csv`, `val_per_image.csv`, `val_per_class.csv`, `val_per_pid.csv`, `summary.json`, `smoke/smoke_report.json`, `figures/`, `predictions/`, `train_seg.log`, `predict_seg.log`).
- `outputs/thesis_experiments/04_5_segmentation/ROI_RETRIEVAL_PROTOCOL.md`
- `outputs/thesis_experiments/04_5_segmentation/ORACLE_FUSION_STUDY_DESIGN.md`

---

## 4. Toàn bộ Lệnh Thực tế đã Chạy

```powershell
# 1. Xác minh SHA-256 manifest, GPU CUDA và Morphology Lock 4.4.2.1-v1 trước thực nghiệm
Get-FileHash "d:\Khóa luận tốt nghiệp\brain-mri-cbir\data\processed\master_manifest.csv" -Algorithm SHA256
& "d:\Khóa luận tốt nghiệp\brain-mri-cbir\.venv\Scripts\python.exe" -c "import yaml; from pathlib import Path; from cbir.morphology_lock import verify_lock, CFG; print('LOCK PASS:', verify_lock(yaml.safe_load(CFG.read_text(encoding='utf8')))['version'])"

# 2. Nhiệm vụ 1: Retrain đối chứng DINOv3 Trial 3 + Đánh giá 3 Encoder + Kiểm toán HPO
& "d:\Khóa luận tốt nghiệp\brain-mri-cbir\.venv\Scripts\python.exe" -u "d:\Khóa luận tốt nghiệp\brain-mri-cbir\train\retrain_dinov3_trial3.py" 2>&1 | Tee-Object -FilePath "outputs/thesis_experiments/dinov3_hpo/trial3_confirmatory/retrain_trial3.log"

# 3. Nhiệm vụ 2: Unit tests & GPU Smoke Test cho ResNet-50 + U-Net (tu-resnet50 cục bộ)
& "d:\Khóa luận tốt nghiệp\brain-mri-cbir\.venv\Scripts\python.exe" -m unittest discover -s tests -p "test_segmentation.py" -v
& "d:\Khóa luận tốt nghiệp\brain-mri-cbir\.venv\Scripts\python.exe" -u "d:\Khóa luận tốt nghiệp\brain-mri-cbir\train\train_seg.py" --mode smoke

# 4. Nhiệm vụ 3: Huấn luyện đầy đủ ResNet-50 + U-Net & Quét ngưỡng [0.35, 0.65]
& "d:\Khóa luận tốt nghiệp\brain-mri-cbir\.venv\Scripts\python.exe" -u "d:\Khóa luận tốt nghiệp\brain-mri-cbir\train\train_seg.py" --mode train 2>&1 | Tee-Object -FilePath "outputs/thesis_experiments/04_5_segmentation/resnet50_unet/train_seg.log"

# 5. Nhiệm vụ 4: Xuất dự đoán phân đoạn cho Train (in-sample) và Validation
& "d:\Khóa luận tốt nghiệp\brain-mri-cbir\.venv\Scripts\python.exe" -u "d:\Khóa luận tốt nghiệp\brain-mri-cbir\train\predict_seg.py" 2>&1 | Tee-Object -FilePath "outputs/thesis_experiments/04_5_segmentation/resnet50_unet/predict_seg.log"

# 6. Xác minh toàn vẹn cuối cùng (SHA-256, Lock 4.4.2.1-v1, unit tests & git status)
& "d:\Khóa luận tốt nghiệp\brain-mri-cbir\.venv\Scripts\python.exe" -m unittest discover -s tests -p "test_segmentation.py" -v
& "d:\Khóa luận tốt nghiệp\brain-mri-cbir\.venv\Scripts\python.exe" -m unittest discover -s tests -p "test_dinov3_hpo.py" -v
git status --short
```

---

## 5. Kết quả Unit Tests và Smoke Tests

- `tests/test_segmentation.py`: **7/7 PASSED** (`5.91s`) — shape `(2,1,224,224)`, gradient flow, `BCEDiceLoss` FP32 & empty-safe, synthetic Dice/IoU, synthetic HD95 (`3.0 px` & empty `NaN`/`0.0`), image-mask sync & no `VerticalFlip`, restore `224→512`, zero PID leakage & Test lock (`PermissionError`).
- `tests/test_dinov3_hpo.py`: **6/6 PASSED** (`7.94s`) — không hồi quy.
- **GPU Smoke Test (`train/train_seg.py --mode smoke`):** **PASS**
  - Tập con tách biệt PID trong Figshare Train (`48` train / `12` PID, `18` val / `6` PID).
  - Loss giảm & hữu hạn: `1.951532 → 1.853074` (0 NaN/Inf, 0 OOM).
  - Peak VRAM: **`1.0024 GB`** (`< 5.4 GB`).
  - Checkpoint save & reload max diff: **`0.00e+00`**; Probability map hợp lệ trong `[0, 1]`.

---

## 6. Kết quả DINOv3 Trial 3 & Kiểm toán HPO

### 6.1. Siêu tham số chưa làm tròn & Kết quả Huấn luyện Trial 3
- `backbone_lr = 2.6733218914473578e-05`, `head_lr = 5.528068056787557e-05`, `weight_decay = 0.005731668711166178`, `layer_decay = 0.6960178203706489`.
- **Kết luận HPO chính thức v1.1 giữ nguyên:** Trial 0 (`D1`) vẫn là cấu hình thắng chính thức (`objective = 0.566929`).
- **Huấn luyện Trial 3 (Train `2.151` / Val `458`, Seed `42`):** Best Epoch **`16`** / `26` epochs | Val Accuracy = **`99.78%`** (`457/458`, chỉ 1 lỗi `pituitary → meningioma`) | Val Macro-F1 = **`99.72%`** | Val ECE = **`0.0842`** | Peak VRAM = **`1.435 GB`** | Thời gian train = **`647.45 s`**.

### 6.2. Kiểm toán Optuna HPO Intermediate Values (Lý do Trial 4–9 bị Prune ở Epoch 6)
- **Trial 0–2 có báo cáo intermediate values không?** **KHÔNG** (`0` intermediate values cho cả 3 trial).
- **Trial được MedianPruner dùng làm tham chiếu:** Chỉ duy nhất **Trial 3** (`step 6 value = 0.9632`).
- **Nguyên nhân:** Trong `train/dinov3_hpo.py` dòng 375, `trial.report(best_f1, step=epoch)` bị đặt bên trong `if trial.number >= n_startup_trials` (`n_startup_trials = 3`). Do đó Trial 0–2 không ghi nhận lịch sử; khi Trial 3 hoàn thành, giá trị epoch 6 của Trial 3 (`0.9632`) trở thành ngưỡng median duy nhất, khiến toàn bộ Trial 4–9 (`0.8840–0.9540` ở epoch 6) bị prune ngay lập tức tại epoch 6.
- **Hạn chế pruning proxy:** Dùng `inner_val Macro-F1` sớm ở epoch 6 làm proxy cho `Morphological nDCG@10` gây lệch mục tiêu (các cấu hình `backbone_lr` nhỏ hội tụ chậm hơn ở epoch 6 có thể vẫn giữ hình học không gian đặc trưng tốt hơn). Đề xuất cho nghiên cứu tương lai: luôn gọi `trial.report(...)` cho mọi trial kể cả startup trials và tăng `n_warmup_steps` hoặc chấm trực tiếp `morph_ndcg10` định kỳ.

---

## 7. Bảng So sánh D1, Trial 3 và ConvNeXt V1 (Official Validation: 458 ảnh / 34 PID)

| Mô hình | Best Ep | Val Acc | Val Macro-F1 | Sem P@1 | Sem P@5 | Sem P@10 | Sem mAP | Sem Macro-mAP | Morph nDCG@5 | Morph nDCG@10 | Morph PD nDCG@10 | Morph Dist@5 | Morph Dist@10 | Latency (ms) | VRAM (MiB) | Params (M) | Pareto |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConvNeXt V1** | 29 | 0.9934 | 0.9921 | 0.9934 | 0.9934 | 0.9934 | 0.9955 | 0.9944 | 0.5659 | 0.5758 | 0.5752 | 0.7959 | 0.8020 | 20.90 | 130.9 | 27.82 | NO |
| **DINOv3 D1 (Trial 0)** | 8 | 0.9956 | 0.9945 | 0.9891 | 0.9930 | 0.9939 | 0.9967 | 0.9960 | **0.5811** | **0.5883** | **0.5910** | **0.7639** | **0.7816** | **20.79** | 220.8 | 27.82 | **YES** |
| **DINOv3 Trial 3** | 16 | **0.9978** | **0.9972** | **0.9956** | **0.9974** | **0.9976** | **0.9986** | **0.9985** | 0.5756 | 0.5842 | 0.5832 | 0.7770 | 0.7838 | 31.64* | 663.6* | 27.82 | **YES** |

*\*Ghi chú kỹ thuật: Global Retrieval của Trial 3 chạy trong cùng tiến trình ngay sau vòng train (với `batch_size=8` theo `retrieval_modern.yaml`), nên `peak_vram_MiB` và latency phản ánh trạng thái bộ nhớ phiên chạy đó; số tham số giống hệt D1 (`27.822M`).*

### Paired Cluster Bootstrap 95% CI theo PID (`34` PID, `B = 10.000`, `seed = 20261220`)
- **Semantic mAP:**
  - `Trial 3 − D1`: **`+0.001946`**, 95% CI **`[+0.000973, +0.003276]`** (**Loại trừ 0**, `p < 0.0001`).
  - `Trial 3 − ConvNeXt V1`: `+0.003137`, 95% CI `[-0.000039, +0.008214]` (chứa 0, `p = 0.2426`).
  - `D1 − ConvNeXt V1`: `+0.001191`, 95% CI `[-0.001820, +0.005488]` (chứa 0, `p = 0.5740`).
- **Morphology nDCG@10 (4.4.2.1-v1 / 4.4.3-modern-v1):**
  - `D1 − ConvNeXt V1`: **`+0.012527`**, 95% CI **`[+0.002557, +0.023204]`** (**Loại trừ 0**, `p = 0.0138`).
  - `Trial 3 − ConvNeXt V1`: `+0.008431`, 95% CI `[-0.002983, +0.019392]` (chứa 0, `p = 0.1516`).
  - `Trial 3 − D1`: `-0.004096`, 95% CI `[-0.019810, +0.008613]` (chứa 0, `p = 0.5782` — không khác biệt có ý nghĩa thống kê).
- **Pareto Frontier:** Cả **DINOv3 D1** (dẫn đầu Hình thái: `0.5883`) và **DINOv3 Trial 3** (dẫn đầu Ngữ nghĩa: `0.9986`) đều nằm trên biên Pareto và vượt trội **ConvNeXt V1** trên cả hai trục.

---

## 8. Kết quả Segmentation (`ResNet-50 + U-Net`, Figshare Validation: 458 ảnh / 34 PID)

- **Kiến trúc:** `smp.Unet(encoder_name="tu-resnet50", encoder_weights=True, classes=1)` (`32.52M` tham số), input `224×224`, đánh giá trên hệ tọa độ ảnh gốc `512×512`.
- **Huấn luyện:** Best Epoch **`24`** / `34` epochs (early stopping patience 10) | Thời gian train = **`1.198,51 s`** (`~20 phút`) | Peak VRAM = **`1.6804 GB`** | OOM retries = `0` | Latency (BS=1 GPU) = **`26.36 ms/ảnh`**.
- **Quy tắc HD95:** Đơn vị **pixel** trên ảnh gốc `512×512`; cả hai mask rỗng = `0.0 px`; một bên rỗng = `NaN` (loại khỏi trung bình/trung vị và thống kê riêng số ca `hd95_undefined_empty_pred`). `All-Slices Dice` và `FMR` ghi `N/A` vì Figshare 100% là lát cắt có u.

### Tổng hợp Ngưỡng Mặc định vs. Ngưỡng Quét (`[0.35, 0.65]`, bước `0.05`)
| Ngưỡng `τ` | Tumor-Only Dice | Mean IoU | HD95 Mean (px) | HD95 Median (px) | Empty Pred Count | Patient Macro Dice |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0.50` (Mặc định) | `0.7576 ± 0.2577` | `0.6625 ± 0.2600` | `24.80` | `11.41` | `14` | — |
| **`0.35` (Đã chọn theo Val Dice)** | **`0.7615 ± 0.2543`** | **`0.6665 ± 0.2572`** | **`25.51`** | **`11.18`** | **`13`** | **`0.7586`** |

### Kết quả Phân đoạn theo Từng Loại U (tại `τ = 0.35`)
| Loại u | Số ảnh Val | Dice Mean ± Std | IoU Mean ± Std | HD95 Mean (px) | HD95 Median (px) | Số ca dự đoán rỗng |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Meningioma** | 107 | **0.8574 ± 0.1947** | **0.7853 ± 0.2115** | 19.61 | 6.90 | 3 |
| **Pituitary** | 138 | **0.8251 ± 0.1842** | **0.7327 ± 0.1998** | **15.12** | **5.99** | **0** |
| **Glioma** | 213 | 0.6721 ± 0.2884 | 0.5639 ± 0.2717 | 35.59 | 23.65 | 10 |

- **Xuất dự đoán Nhiệm vụ 4 (`train/predict_seg.py`, `τ = 0.35`, `checkpoint_sha256 = ffbd5e8b...`):**
  - `Train (in_sample=True)`: `2.151` ảnh (`28` ca empty mask), gắn cảnh báo tường minh không dùng như OOF sạch.
  - `Validation (in_sample=False)`: `458` ảnh (`13` ca empty mask).

---

## 9. Biểu đồ và Hình ảnh Thực nghiệm (PNG 300 DPI + SVG)

- **DINOv3 Trial 3 (`outputs/thesis_experiments/dinov3_hpo/trial3_confirmatory/figures/`):**
  - `trial3_training_curve.{png,svg}`
  - `pareto_semantic_vs_morphology.{png,svg}`
  - `encoder_comparison_3way.{png,svg}`
- **Segmentation `ResNet-50 + U-Net` (`outputs/thesis_experiments/04_5_segmentation/resnet50_unet/figures/`):**
  - `training_curve.{png,svg}`
  - `threshold_sweep.{png,svg}`
  - `qualitative_examples.{png,svg}` (3 ca tốt, 3 ca trung bình, 3 ca kém kèm chồng lớp TP/FP/FN).

---

## 10. Thời gian Chạy và VRAM

| Tác vụ | Thời gian chạy thực tế | Peak VRAM (GB) | Giới hạn an toàn |
| :--- | :---: | :---: | :---: |
| Retrain DINOv3 Trial 3 + Đánh giá 3 Encoder + Checker | `28m 37s` (`train: 647.45s`) | `1.435 GB` | `≤ 5.4 GB` (Đạt) |
| Segmentation Unit Tests + GPU Smoke Test | `59s` | `1.0024 GB` | `≤ 5.4 GB` (Đạt) |
| Huấn luyện đầy đủ `ResNet-50 + U-Net` + Threshold Sweep | `22m 38s` (`train: 1198.51s`) | `1.6804 GB` | `≤ 5.4 GB` (Đạt) |
| Xuất Dự đoán Train + Validation (`predict_seg.py`) | `3m 28s` | `< 1.0 GB` | `≤ 5.4 GB` (Đạt) |

---

## 11. Kết quả Kiểm tra Manifest SHA-256 và Protocol Lock

- **`data/processed/master_manifest.csv` SHA-256:** `202ce6468793a998d39d3a9401cb6ddef7000c5033cadf3e1ecf5457845314f2` — **KHỚP 100%** trước và sau mọi thực nghiệm.
- **Morphology Protocol Lock (`configs/morphology_lock.json`):** Phiên bản **`4.4.2.1-v1`** — **PASS** trước và sau mọi thực nghiệm.
- **Optuna HPO v1.1 (`study/best_config.json`):** Không bị thay đổi (`best_trial_number = 0`, `is_d1_baseline = True`, `objective = 0.566929`).
- **Tập Test:** Hoàn toàn đóng (`test_locked = True`), không có bất kỳ lượt suy luận hay chọn tham số nào trên Test.

---

## 12. Những Vấn đề Chưa Giải quyết / Lưu ý Cần Xem xét

1. **Ngưỡng phân đoạn tối ưu chạm biên dưới `τ = 0.35`:** Trên lưới `[0.35, 0.65]`, Val Tumor-Only Dice tăng nhẹ đơn điệu khi giảm `τ` từ `0.65` (`0.7516`) xuống `0.35` (`0.7615`). Sáng hôm sau có thể quyết định giữ nguyên `0.35` theo protocol đã khóa hay mở rộng khảo sát nhẹ (chỉ trên Validation) nếu cần.
2. **Chất lượng phân đoạn Glioma (`Dice = 0.6721`, `10` ca empty pred):** Do bờ Glioma thâm nhiễm mờ hơn Meningioma (`0.8574`) và Pituitary (`0.8251`). Khi chuyển sang Giai đoạn kế tiếp, các kiến trúc `ConvNeXt-Tiny + UPerNet` / `Swin-Tiny + UPerNet` có thể cải thiện đáng kể vùng Glioma.
3. **Trọng số encoder `tu-resnet50` thay cho `smp-hub/resnet50.imagenet`:** Do môi trường sandbox không có mạng ra HuggingFace Hub, `ResNet-50 + U-Net` đã sử dụng `tu-resnet50` (trọng số ImageNet `timm` đã cache sẵn cục bộ — đồng nhất với encoder `ResNet-50` ở Tác vụ A).
4. **Đo lại latency/VRAM độc lập của DINOv3 Trial 3 (tùy chọn):** Vì Global Retrieval của Trial 3 chạy trong cùng tiến trình sau huấn luyện, nếu muốn số `peak_vram_MiB` và `latency_median_ms` đo trong tiến trình suy luận sạch giống hệt D1, có thể chạy lại riêng bước trích xuất trong một tiến trình Python mới (~30 giây).

---

## 13. Đề xuất Công việc Sáng Hôm Sau

1. **Rà soát và chốt Encoder chính thức:** Xem xét trực tiếp biên Pareto hai trục giữa **DINOv3 D1** (`Morph nDCG@10 = 0.5883`, `Sem mAP = 0.9967`) và **DINOv3 Trial 3** (`Morph nDCG@10 = 0.5842`, `Sem mAP = 0.9986`, vượt D1 có ý nghĩa thống kê trên Semantic mAP).
2. **Phê duyệt & Chạy ROI Retrieval (4 nhánh R0–R3) + Oracle Study** trên Official Validation theo đúng `ROI_RETRIEVAL_PROTOCOL.md` và `ORACLE_FUSION_STUDY_DESIGN.md` sau khi chọn encoder.
3. **Đánh giá Go/No-Go cho Adaptive Gating & 5-fold OOF Segmentation:** Chỉ chạy 5-fold OOF segmentation nếu Oracle Study chứng minh headroom có ý nghĩa thống kê.
4. **Mở rộng Segmentation (nếu cần cải thiện Glioma):** Huấn luyện `ConvNeXt-Tiny + UPerNet` (`micro_batch=8, accum_steps=4, grad_checkpointing=true`) trên Figshare Validation trước khi mở khóa tập Test cuối cùng.

---

## Đính chính 2026-12-26 (Pre-Stage 4.6 review) — giữ nguyên các số liệu ở trên

Các số liệu ở mục 1–13 **không bị sửa**. Các diễn giải dưới đây thay thế cho những câu tương ứng:

1. **"Vượt trội ConvNeXt V1 trên cả hai trục" (mục 7) — quá mạnh.** Theo CI 95% paired cluster bootstrap (34 PID): chỉ `D1 − ConvNeXt V1` trên trục hình thái loại trừ 0 (+0,012527 [+0,002557; +0,023204]). Trục semantic của cả D1 và Trial 3 đều có CI chứa 0 (D1: [−0,001820; +0,005488]; Trial 3: [−0,000039; +0,008214]); hình thái của Trial 3 cũng chứa 0 ([−0,002983; +0,019392]). Cách viết đúng: D1 và Trial 3 nằm trên biên Pareto quan sát được; chỉ D1 có bằng chứng thống kê hơn ConvNeXt V1 ở trục hình thái.
2. **Lợi thế hình thái so với ngẫu nhiên (`morph_delta_random`, cùng tập Validation, không có trong bảng mục 7):** ConvNeXt V1 +0,0413; DINOv3 D1 +0,0538; DINOv3 Trial 3 +0,0497 (baseline ngẫu nhiên nDCG@10 ≈ 0,5345; dư địa tối đa ≈ 0,4655). Các encoder toàn ảnh mới khai thác khoảng 9–12% dư địa; chênh lệch giữa encoder nhỏ so với mức này. Không so trực tiếp với trung vị ngẫu nhiên 0,525–0,598 của Train (tập khác).
3. **Kết luận HPO (mục 6):** Chỉ 4 cấu hình (Trial 0–3) chạy đủ epoch; Trial 4–9 bị prune ở epoch 6 do lỗi `trial.report` nằm sau điều kiện startup. Kết luận đúng: *"HPO v1.1 (4 cấu hình chạy đủ, pruner lỗi) không vượt được baseline D1"*, chưa phải bằng chứng D1 tối ưu. Lỗi đã sửa ở commit `05ffb3a`; chạy lại phải dùng `configs/dinov3_hpo_v2.yaml` (study `dinov3_convnext_tiny_tpe_v2`, output `dinov3_hpo_v2`), v1.1 giữ nguyên. Giới hạn còn lại: checkpoint và pruning vẫn dựa trên Macro-F1 nội bộ, không phải nDCG.
4. **Trạng thái tập Test (mục 11 "Hoàn toàn đóng") — chỉ đúng cho Retrieval và Segmentation.** Test đã mở cho Classification (Giai đoạn 2) và Grad-CAM++ (3.1, việc sửa CAM diễn ra sau khi quan sát lỗi trên Test).
5. **Tái lập augmentation:** các lượt Classification/HPO/Trial 3 trước 2026-12-26 không seed RNG Albumentations 2.x nên không tái lập bit-exact luồng augmentation (checkpoint đã lưu vẫn hợp lệ, không cần train lại). Từ commit `2adb762` đã seed theo worker và có test so pixel giữa hai tiến trình.
6. **Giới hạn còn lại (không đổi trong đợt này):** `cbir/morphology_lock.py` chỉ băm config + hai tài liệu, không băm code scorer (giữ nguyên theo ràng buộc lock `4.4.2.1-v1`); `ROI_RETRIEVAL_PROTOCOL.md` ghi median/IQR (trước đó ghi MAD) và nhánh R3 có lợi thế cấu trúc; 34 PID Validation đã dùng lặp lại cho chọn checkpoint, ngưỡng, encoder và sắp tới fusion.
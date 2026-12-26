# MASTER TASK LIST — Khóa luận Tốt nghiệp: Hệ thống Phân lớp, Phân đoạn & Truy xuất Ảnh MRI U não (CBIR)

> **Đề tài:** Nghiên cứu và xây dựng hệ thống truy xuất ảnh MRI não tương tự dựa trên đặc trưng toàn ảnh và vùng khối u  
> **Phần cứng mục tiêu:** NVIDIA GeForce RTX 3050 Laptop GPU (`6 GB VRAM`, ngưỡng an toàn `<= 5,4 GB`)  
> **Khung thời gian:** `23/11/2026 – 28/02/2027` (**14 tuần — 15 chặng — Tổng cộng `326 giờ`**)  
> **Quy ước ký hiệu:**
> - `[x]` Đã hoàn thành | `[/]` Đang thực hiện | `[ ]` Chưa bắt đầu
> - **`[Mức 1 - Tối thiểu]`** Bắt buộc hoàn thành để bảo vệ an toàn (`ResNet-50` + `U-Net` + CBIR `A/B/C` + Web App trên `Figshare`)
> - **`[Mức 2 - Đủ tốt]`** Mục tiêu trọng tâm khuyến nghị (`+ ConvNeXt-Tiny`, `+ Swin-Tiny`, `+ UPerNet`, `+ Zero-shot Foundation CBIR`, `+ Kiểm định thống kê`)
> - **`[Mức 3 - Nâng cao]`** Điểm nhấn mở rộng nếu dư quỹ giờ (`+ Fine-tune DINOv2 & BiomedCLIP LoRA`, `+ DPT`, `+ BRISC 4 lớp`, `+ Ngoại suy OOD LGG-FLAIR`, `+ ONNX FP16`)

---

## Cập nhật trạng thái thực tế (2026-12-26) — số liệu xem `EXPERIMENT_PROGRESS.md`

- **Đã xong (có log):** Giai đoạn 1 (kiểm toán dữ liệu, manifest khóa), Tác vụ A (ResNet-50/ConvNeXt-Tiny/Swin-Tiny + Grad-CAM++ đã sửa), Global Retrieval 4.1–4.3, Morphology 4.4.2.1-v1 (protocol locked), DINOv3 HPO v1.1 + confirmatory Trial 3, Segmentation baseline ResNet-50 + U-Net (4.5) và audit độc lập 4.5.1 (tag `stage4.5.1-accepted`).
- **Chưa làm:** ConvNeXt/Swin + UPerNet, Retrieval ROI (Stage 4.6), Oracle/Gating, OOD LGG, Web app, báo cáo/luận văn Ch.1–5.
- **Trạng thái Test:** chưa mở cho Retrieval và Segmentation; ĐÃ mở cho Classification và Grad-CAM++. Validation (34 PID) đã dùng nhiều lần → kết quả trên Validation là bằng chứng phát triển.
- Các checkbox chi tiết bên dưới còn theo kế hoạch ban đầu, chưa đồng bộ hoàn toàn; số liệu đúng theo `EXPERIMENT_PROGRESS.md`.
## Bảng Điều khiển Tiến độ Tổng thể & Cổng Kiểm soát

| Mốc / Cổng | Hạn chót | Chặng | Điều kiện Nghiệm thu (Definition of Done) | Trạng thái |
| :---: | :---: | :---: | :--- | :---: |
| **Mốc `M1`** | `06/12/2026` | Cuối Tuần 2 | Khóa `master_manifest.csv` (`sha256: 202ce646...`), `assert` 0% rò rỉ `PID`, Báo cáo + 4 biểu đồ kiểm toán 3 lớp, nháp Chương 1–2. | `[/]` *Đã xong kỹ thuật & Báo cáo M1 (còn nháp Ch.1–2)* |
| **Cổng `Go/No-Go 1`** | `20/12/2026` | Cuối Tuần 4 | Nếu chưa xong 3 họ `ResNet-50 + ConvNeXt-Tiny + Swin-Tiny` (Tác vụ A) **HOẶC** quỹ giờ `< 25h/tuần` → **Cắt bỏ hoàn toàn `[Mức 3]`**. | `[ ]` Chờ kích hoạt |
| **Mốc `M2`** | `20/12/2026` | Cuối Tuần 4 | Bảng kết quả Tác vụ A (`>= 3` họ mô hình) + đối chứng rò rỉ `random_split` vs `patient_split` trên `ResNet-50` + bộ ảnh `Grad-CAM++`. | `[ ]` Chưa bắt đầu |
| **Cổng `Go/No-Go 2`** | `03/01/2027` | Cuối Tuần 6 | Nếu chưa xong `ResNet-50` (Phân lớp) + `ResNet-50 + U-Net` (Phân đoạn) → **Hạ ngay xuống `[Mức 1]`**, dừng train thêm model khác. | `[ ]` Chờ kích hoạt |
| **Mốc `M3`** | `10/01/2027` | Cuối Tuần 7 | Bảng kết quả Tác vụ B (`>= 3` encoder) + kiểm định thống kê (`McNemar` / `Wilcoxon`) A & B + phân tích 3–5 ca lỗi + chốt 2 model tốt nhất. | `[ ]` Chưa bắt đầu |
| **Mốc `M4`** | `24/01/2027` | Cuối Tuần 9 | Bảng đối sánh CBIR **Phương án A vs. B (`+20%` ROI từ mask dự đoán) vs. C** + `Zero-shot` trên `FAISS IndexFlatIP` + đóng gói `.faiss` + xong Chương 3. | `[ ]` Chưa bắt đầu |
| **Mốc `M5`** | `04/02/2027` | Thứ 5 Tuần 11 | Demo trực tiếp Web App (`FastAPI` + `Streamlit`/`React`) chạy mượt cục bộ trên RTX 3050 trước kỳ nghỉ Tết (`06/02`) + xong Chương 4. | `[ ]` Chưa bắt đầu |
| **Bảo vệ KLTN** | `28/02/2027` | Cuối Tuần 14 | Toàn văn Khóa luận Chương 1–5 khớp 100% log thực nghiệm, Repo Git tái lập sạch, Slide 15–20 phút & Video demo dự phòng. | `[ ]` Chưa bắt đầu |

---

## GIAI ĐOẠN 1: Thiết lập Nền tảng, Kiểm toán Rò rỉ 3 Lớp & Đóng băng Dữ liệu (Tuần 1–2 | `62h`)

### Tuần 1 (`23/11 – 29/11/2026` | `37,0h`) — Môi trường, Khảo sát Dữ liệu & Benchmark Phần cứng
- [x] **`[Mức 1]` Khởi tạo kho mã nguồn & Quy tắc cốt lõi:**
  - [x] Tạo cấu trúc thư mục chuẩn (`data/`, `models/`, `train/`, `cbir/`, `web/`, `configs/`, `outputs/`, `docs/`).
  - [x] Thiết lập `.gitignore` (chặn `data/raw/`, `data/processed/`, `outputs/`, `.venv/`, `.vscode/`, trọng số `.pt/.pth/.onnx/.faiss`).
  - [x] Biên soạn quy tắc kỹ thuật bắt buộc tại `.agents/rules/mri_thesis_rules.md` và tài liệu gốc `README.md`.
  - [x] Biên soạn bộ 3 tài liệu thiết kế nguồn tại `docs/sources/01_ho_so_de_tai.md`, `02_chien_luoc_du_lieu.md`, `03_lo_trinh_va_moc_m1_m5.md`.
  - [x] Chuẩn hóa tệp cấu hình trung tâm `configs/default.yaml` (ánh xạ nhãn duy nhất, siêu tham số, chuẩn hóa, cấu hình CBIR & Web).
- [x] **`[Mức 1]` Cài đặt môi trường Python & GPU CUDA:**
  - [x] Cài đặt `.venv` (`Python 3.10`), `torch==2.5.1+cu121`, `timm==1.0.31`, `segmentation_models_pytorch==0.6.0`, `open_clip_torch==4.2.2`, `peft==0.21.3`, `faiss-cpu==1.16.0`, `albumentations==2.0.8` (loại bỏ `onnxruntime-gpu` sớm để tránh xung đột).
  - [x] Xuất tệp khóa thư viện `requirements.txt`.
- [x] **`[Mức 1]` Thu thập & Kiểm tra trực quan 3 bộ dữ liệu gốc:**
  - [x] Tải đủ `Figshare` (`3.064` tệp `.mat`), `BRISC 2025` (`6.000` ảnh + `4.793` mask), `LGG-FLAIR` (`3.929` lát cắt `.tif` / `110` bệnh nhân).
  - [x] Viết & chạy `data/check_figshare_mat.py` (ưu tiên `h5py`, fallback `scipy`, chuyển vị `.T`, `assert image.shape == mask.shape`, xuất `outputs/figshare_check_10.png`).
  - [x] Viết & chạy `data/inspect_datasets.py` thống kê số lát cắt, phân bố lớp, số `PID` và kích thước gốc cả 3 bộ.
- [x] **`[Mức 1]` Kiểm thử module lọc trùng trên 100 ảnh mẫu:**
  - [x] Viết `data/dedup_utils.py` (Lớp 1 `SHA-256` file/pixel + xuất `PNG 8-bit`; Lớp 2 `NCC` bất biến 8 hướng $D_4$ ở `128×128`).
  - [x] Viết & chạy `data/test_dedup_utils.py` trên 100 ảnh mẫu + 3 bản sao giả (bắt đủ `3/3` với `NCC = 1.0000`).
- [x] **`[Mức 1]` Đo kiểm VRAM thực tế trên RTX 3050 (`train/benchmark_vram.py`):**
  - [x] Viết `train/benchmark_vram.py` và vá forward hook `patch_embed` cho `LoRA + Gradient Checkpointing` cùng head `nn.Linear(512, 3)` cho `BiomedCLIP`.
  - [x] Chạy lưu bảng log thực đo `outputs/vram_benchmark.csv` & `.json` cho cả 8 cấu hình (`0,18–1,98 GB VRAM` PyTorch allocated, `assert grad_ok = True` 8/8).

### Tuần 2 (`30/11 – 06/12/2026` | `25,0h`) — Lọc trùng 3 Lớp, Khóa Split & Nghiệm thu Mốc `M1`
- [x] **`[Mức 1]` Chạy đường ống làm sạch & chống rò rỉ toàn tập (`12.993` ảnh):**
  - [x] Viết & chạy `data/build_manifest.py`: chuẩn hóa phân vị `1%–99%`, xuất toàn bộ ảnh & mask `PNG 8-bit` không nén mất mát giữ nguyên khung gốc (tránh *double-interpolation* khi cắt ROI), trích riêng kênh 1 (`FLAIR`) cho `LGG-FLAIR`.
  - [x] Chạy Lớp 1 (`SHA-256` kép) & Lớp 2 (`NCC ≥ 0,98` 8 hướng $D_4$): phát hiện `144` ảnh trùng pixel nội bộ BRISC và truy vết `2.086` ảnh BRISC về `204 PID` Figshare.
  - [x] Viết & chạy `data/layer3_cluster.py`: trích xuất đặc trưng `DINOv2 ViT-S/14` (`384-dim`), hiệu chuẩn ngưỡng tối ưu `t* = 0,965` trên `233 PID` thật Figshare (`Precision = 93,48%`, cỡ cụm giả-PID tối đa `14` lát), nối thêm `1.235` liên kết `BRISC → Figshare` và `291` liên kết nội bộ.
- [x] **`[Mức 1]` Phân chia tập mẫu theo bệnh nhân & Niêm phong `master_manifest.csv`:**
  - [x] Chia Nhánh 1 `Figshare` `70/15/15` theo `PID` (`2.151 train / 458 val / 455 test` ~ `162 / 34 / 37 PID`) + cột `fold5` (`StratifiedGroupKFold`).
  - [x] Chia Nhánh 2 `BRISC 2025` thành 2 chế độ sạch: `split` (lọc `2.973` ảnh train dính cụm test sang `excluded_leak`) và `split_2b` (tái chia `70/15/15` theo cụm: `4.138 train / 838 val / 880 test`).
  - [x] Khóa Nhánh 3 `LGG-FLAIR` (`3.929` lát / `110 PID`) thành `ood_test`.
  - [x] Kiểm định `assert` giao tập 3 chiều (`train ∩ val = train ∩ test = val ∩ test = ∅`) đạt `PASSED` và niêm phong `data/processed/master_manifest.csv.sha256` (`202ce646...`).
- [x] **`[Mức 1]` Xuất biểu đồ & Báo cáo Kiểm toán Rò rỉ Mốc `M1`:**
  - [x] Viết & chạy `data/plot_m1_audit.py` sinh bộ biểu đồ lưu tại `docs/figures/m1/` (`fig0` → `fig3`).
  - [x] Biên soạn báo cáo nghiệm thu `docs/m1_bao_cao_kiem_toan_du_lieu.md` (kèm bản độc lập nhúng ảnh Base64 `outputs/audit/m1_bao_cao_kiem_toan_du_lieu.html`) và commit gắn tag `week2-m1`.
- [ ] **`[Mức 1]` Viết cuốn chiếu bản thảo Chương 1 & Chương 2 (`docs/thesis_draft/`):**
  - [ ] Soạn thảo **Chương 1** (*Đặt vấn đề, Mục tiêu 3 tác vụ, Đóng góp & Phạm vi giới hạn y khoa*).
  - [ ] Soạn thảo **Chương 2** (*Khảo sát phả hệ dữ liệu MRI, Bằng chứng ô nhiễm benchmark & Quy trình tiền xử lý chống rò rỉ 3 lớp*) kèm 4 hình từ Mốc M1.

---

## GIAI ĐOẠN 2: Tác vụ A — Phân lớp Khối u Não & Giải thích Mô hình XAI (Tuần 3–4 | `49h`)

### Tuần 3 (`07/12 – 13/12/2026` | `24,0h`) — Khung Huấn luyện Chuẩn, `ResNet-50` & Đối chứng Rò rỉ
- [x] **`[Mức 1]` Xây dựng tầng nạp dữ liệu `data/dataset.py`:**
  - [x] Viết class `BrainMRIDataset` đọc trực tiếp từ `master_manifest.csv` theo `source_dataset`, `split` (hoặc `fold5`), hỗ trợ cả chế độ Phân lớp `(img_tensor, label_id, meta)` và Phân đoạn `(img_tensor, mask_tensor, meta)`.
  - [x] Cài đặt kiểm tra tự động `assert` không giao thoa `patient_or_cluster_id` giữa `train_loader`, `val_loader`, `test_loader` ngay khi khởi tạo.
  - [x] Tích hợp pipeline `Albumentations` đọc tham số từ `configs/default.yaml`: resize `224×224`, nhân 3 kênh, chuẩn hóa `ImageNet` / `OpenCLIP`, tăng cường trên `train` (`HorizontalFlip p=0.5`, `Rotate ±15°`, `ShiftScaleRotate ±5%`, **tuyệt đối không có `VerticalFlip`**).
  - [x] Viết & chạy đạt 4/4 unit test trong `data/test_dataset.py` (shape `(B, 3, 224, 224)`, cấm `VerticalFlip`, `assert` 0% rò rỉ và tính tất định của `seed`).
- [x] **`[Mức 1]` Xây dựng kiến trúc mô hình Phân lớp `models/classifiers.py`:**
  - [x] Viết hàm factory `build_classifier(model_name, num_classes, cfg)` hỗ trợ đồng nhất cả 5 họ:
    1. `resnet50` (`timm`, `2048-dim` feature + Linear head)
    2. `convnext_tiny` (`timm`, `768-dim` feature + LayerNorm + Linear head)
    3. `swin_tiny` (`swin_tiny_patch4_window7_224`, `768-dim` + Linear head)
    4. `dinov2_vits14` (`vit_small_patch14_dinov2.lvd142m`, `384-dim`, hỗ trợ cả `Partial FT` 3 khối cuối và `LoRA r=8, alpha=16` kèm forward hook `patch_embed` cho Gradient Checkpointing)
    5. `biomedclip_vitb16` (`open_clip`, `512-dim post-proj` + `LoRA r=8, alpha=16` trên `qkv, proj` + `nn.Linear(512, num_classes)` bọc ngoài)
  - [x] Đảm bảo mọi mô hình đều có phương thức `.extract_features(x)` trả về vector đặc trưng trước lớp phân loại để tái sử dụng nguyên vẹn ở **Tác vụ C (CBIR)** (đã test `5/5` mô hình đạt `OK`).
- [x] **`[Mức 1]` Xây dựng khung huấn luyện & chỉ số chuẩn (`train/utils.py`, `train/metrics_cls.py`, `train/train_cls.py`):**
  - [x] Hàm cố định hạt giống toàn cục `seed_everything(seed)` (`random`, `numpy`, `torch`, `cuda`, `cudnn.deterministic=True`, `cudnn.benchmark=False`).
  - [x] Vòng lặp huấn luyện chuẩn: `AMP FP16` (`GradScaler`), `Gradient Accumulation` giữ cố định `Effective BS = 32` (`16×2` hoặc `8×4`), `scaler.unscale_` trước `clip_grad_norm_(1.0)`, `CrossEntropyLoss` có `label_smoothing=0.1` + trọng số lớp nghịch đảo tần suất (`class_weights` tính riêng trên `train`).
  - [x] Lịch học `CosineAnnealingLR` + `Linear Warmup 5 epochs`, `Early Stopping` (`patience=10`) lưu checkpoint tốt nhất theo **`val_macro_f1`**.
  - [x] Bộ chỉ số đánh giá `train/metrics_cls.py`: `Accuracy`, `Macro-Precision`, `Macro-Recall`, **`Macro-F1`**, `Per-class F1`, `Macro ROC-AUC`, **`ECE` (Expected Calibration Error — 15 bins)** và `Confusion Matrix`.
  - [x] Mỗi lượt chạy tự động tạo thư mục riêng `outputs/cls/<run_name>_<timestamp>/` lưu `config_snapshot.yaml`, `summary.json`, `history.csv`, `best_model.pt`, `test_confusion_reliability.png` (VRAM đỉnh thực đo `1,10 GB`).
- [x] **`[Mức 1]` Thực nghiệm Baseline `ResNet-50` & Thí nghiệm Đối chứng Rò rỉ (Đã hoàn tất 7/7 runs):**
  - [x] Huấn luyện `ResNet-50` trên split chuẩn `70/15/15` theo `PID` của Figshare (`Test Acc = 89,89%`, `Macro-F1 = 88,54%`, `ECE = 0,0435`) + kiểm chứng chéo `5-fold CV` theo `fold5` (**`Acc = 92,84% ± 3,38%`**, **`Macro-F1 = 91,95% ± 4,15%`**, `ROC-AUC = 97,62% ± 1,95%`, `ECE = 0,0589 ± 0,0235`).
  - [x] Chạy **Thí nghiệm Đối chứng Rò rỉ (`random_split_leakage_control`)** (`99,35%` ảnh test lộ bệnh nhân → `Test Acc = 97,17%`, `Macro-F1 = 96,85%`, chứng minh tỷ lệ lỗi thực tế cao gấp **`2,5×–3,6×`** và số ca đoán sai tự tin `> 0,90` tăng gấp **`4,8×`** khi sang bệnh nhân mới); lưu tổng hợp tại `outputs/cls/week3_resnet50_suite_summary.json` và hình `docs/figures/w3/fig_week3_leakage_control.png`.

### Tuần 4 (`14/12 – 20/12/2026` | `25,0h`) — Mở rộng Họ Mô hình Phân lớp, XAI & Chốt Mốc `M2`
- [x] **`[Mức 2]` Huấn luyện nhóm CNN hiện đại & Vision Transformer trên Figshare:**
  - [ ] Huấn luyện `ConvNeXt-Tiny` (`224×224`, `BS = 16 × 2 = 32`, `AMP FP16`, `lr = 1e-4`).
  - [ ] Huấn luyện `Swin-Tiny` (`224×224`, `BS = 16 × 2 = 32`, `AMP FP16`, kiểm tra kỹ `Warmup 5 epochs`).
- [x] **`[Mức 2]` Giải thích mô hình thị giác (`train/xai.py`):**
  - [ ] Cài đặt **`Grad-CAM++`** cho `ResNet-50`, `ConvNeXt-Tiny`, `Swin-Tiny` *(và **`Attention Rollout`** nếu chạy nhóm ViT ở Mức 3)*.
  - [ ] Xuất lưới đối chiếu trực quan trên tập `val`/`test` gồm **6 ca dự đoán đúng điển hình** (2 ca mỗi loại u) và **6 ca dự đoán sai / độ tự tin thấp** để kiểm chứng mô hình tập trung vào khối u thay vì viền sọ hay nhiễu nền.
- [ ] **`[Mức 3 - Tùy chọn nếu dư giờ trước 20/12]` Huấn luyện Foundation Models Tác vụ A:**
  - [ ] Huấn luyện `DINOv2 ViT-S/14` (`BS = 8 × 4 = 32`, `AMP + GC`, đối chiếu nhanh `Linear Probing` vs `LoRA r=8` / `Partial FT`).
  - [ ] Huấn luyện `BiomedCLIP ViT-B/16` (`BS = 8 × 4 = 32`, `AMP + GC + LoRA r=8, alpha=16, dropout=0.1`).
  - [ ] *(Mở rộng Nhánh 2 nếu kịp)* Chạy đánh giá 4 lớp trên `BRISC 2025` (`split_2b`).
- [ ] **Đánh giá Cổng `Go/No-Go 1` & Nghiệm thu Mốc `M2` (`20/12/2026`):**
  - [ ] Kiểm tra điều kiện `Go/No-Go 1` (đã xong đủ 3 họ `ResNet-50`, `ConvNeXt-Tiny`, `Swin-Tiny` và duy trì quỹ giờ `>= 25h/tuần` hay chưa).
  - [ ] Tổng hợp **Bảng A (Kết quả Tác vụ A)** + bộ hình `Confusion Matrix`, `Reliability Diagram (ECE)` và `Grad-CAM++` vào báo cáo `docs/m2_bao_cao_phan_lop.md`.

---

## GIAI ĐOẠN 3: Tác vụ B — Phân đoạn Khối u, Kiểm định Thống kê & Chốt Model (Tuần 5a–7 | `64h`)

### Tuần 5a (`21/12 – 24/12/2026` | `14,0h`) — Khung Phân đoạn & Baseline `ResNet-50 + U-Net`
- [x] **`[Mức 1]` Xây dựng mô hình, hàm mất mát & chỉ số Phân đoạn (`models/segmenters.py`, `train/losses_seg.py`, `train/metrics_seg.py`):**
  - [ ] Viết `build_segmenter(model_name, cfg)` tạo kiến trúc phân đoạn nhị phân (`classes=1`):
    1. `ResNet-50 + U-Net` (`smp.Unet("resnet50", encoder_weights="imagenet", classes=1)`)
    2. `ConvNeXt-Tiny + UPerNet` (`smp.UPerNet("tu-convnext_tiny", ...)` kèm `grad_checkpointing`)
    3. `Swin-Tiny + UPerNet` (`smp.UPerNet("tu-swin_tiny_patch4_window7_224", ...)` kèm `grad_checkpointing`)
  - [ ] Viết `BCEDiceLoss` trong `train/losses_seg.py`: **bắt buộc bọc trong `torch.amp.autocast('cuda', enabled=False)`** ép `logits.float()`, `targets.float()` để chống underflow `FP16`; tính **Batch-level Soft Dice** với `eps = 1e-6`.
  - [ ] Viết bộ chỉ số phân đoạn chuẩn trong `train/metrics_seg.py`:
    - Trên lát cắt có u: **`Tumor-Only Dice (DSC)`**, **`Mean IoU (Jaccard)`**, **`HD95` (95th Percentile Hausdorff Distance, đơn vị pixel)**.
    - Trên tập có lát không u (`BRISC`, `LGG-FLAIR`): bổ sung **`All-Slices Dice`** và **`False Mask Rate (FMR %)`**; với `Figshare` xuất `N/A`.
- [x] **`[Mức 1]` Huấn luyện `ResNet-50 + U-Net` & Quét ngưỡng $\tau$:**
  - [ ] Viết `train/train_seg.py` và huấn luyện `ResNet-50 + U-Net` trên `Figshare` (`BS = 16 × 2 = 32`, `AMP FP16` forward + `FP32` loss).
  - [ ] Quét ngưỡng nhị phân hóa tối ưu $\tau \in [0.35, 0.65]$ (bước `0.05`) trên tập **`val`** (tuyệt đối không chạm tập `test`).
  - [ ] Viết cuốn chiếu **Chương 3 — Phần 1** (*Cơ sở lý thuyết kiến trúc mô hình, tối ưu hóa VRAM & kết quả Tác vụ A*).

### Tuần 5b (`25/12 – 27/12/2026` | `10,0h`) — `ConvNeXt-Tiny + UPerNet` (Chạy đêm & Ôn thi đợt 1)
- [ ] **`[Mức 2]` Huấn luyện nền qua đêm `ConvNeXt-Tiny + UPerNet`:**
  - [ ] Cấu hình `micro_batch = 8, accum_steps = 4` (`Effective BS = 32`) + bật `Gradient Checkpointing`, treo máy chạy ban đêm trên `Figshare`.
  - [ ] Ban ngày ưu tiên ôn tập 2 môn thi học kỳ (*Kiến trúc máy tính* `28/12` & *Kiểm thử phần mềm* `29/12`).

### Tuần 6 (`28/12/2026 – 03/01/2027` | `18,0h`) — Tuần Thi Học kỳ & `Swin-Tiny + UPerNet`
- [ ] Hoàn thành 2 môn thi ngày `28/12` và sáng `29/12`.
- [ ] **`[Mức 2]` Huấn luyện `Swin-Tiny + UPerNet` (từ chiều `29/12`):**
  - [ ] Chạy `Swin-Tiny + UPerNet` (`224×224`, `BS = 8 × 4 = 32`, `Warmup 5 epochs`, `Gradient Checkpointing`).
  - [ ] Xuất lưới trực quan hóa chồng lớp `Ảnh gốc | Ground Truth Mask | Predicted Mask | Sai số (FP/FN)` cho cả 3 encoder phân đoạn.
- [ ] **Đánh giá Cổng `Go/No-Go 2` (`03/01/2027`):**
  - [ ] Xác nhận tối thiểu đã có checkpoint hoàn chỉnh cho `ResNet-50` (Cls + Seg) và nhóm `ConvNeXt/Swin`.

### Tuần 7 (`04/01 – 10/01/2027` | `22,0h`) — `Buffer 1`, Kiểm định Thống kê, Phân tích Lỗi & Chốt Mốc `M3`
- [ ] Hoàn thành môn thi *Pháp luật & đạo đức nghề nghiệp* (`06/01/2027`).
- [ ] **`[Mức 2]` Kiểm định ý nghĩa thống kê & Phân tích lỗi định tính (`train/stat_tests.py`):**
  - [ ] Cài đặt **McNemar's test** / **Paired Bootstrap (1.000 lần lấy mẫu)** cho Tác vụ A (so sánh cặp mô hình trên tập `test` sau khi đã khóa toàn bộ cấu hình).
  - [ ] Cài đặt **Wilcoxon signed-rank test** trên điểm `Dice` theo từng lát cắt / từng bệnh nhân cho Tác vụ B.
  - [ ] Chọn lọc và mổ xẻ **3–5 ca thất bại điển hình** (ví dụ: u kích thước rất nhỏ sát nền sọ, u Glioma bờ thâm nhiễm mờ, nhầm lẫn giữa Glioma vùng hố yên và Pituitary).
- [ ] **`[Mức 3 - Tùy chọn nếu dư quỹ giờ ở Tuần 7]` Foundation Segmentation & Ngoại suy OOD:**
  - [ ] Ghép adapter/decoder `DPT` (hoặc FPN đa tầng) cho `DINOv2 ViT-S/14` và `BiomedCLIP ViT-B/16` (`BS = 8 × 4`, `LoRA + GC`).
  - [ ] Chạy đánh giá ngoại suy Zero-shot OOD (`train/eval_ood.py`) của các mô hình phân đoạn trên **Nhánh 3 (`LGG-FLAIR` — `3.929` lát cắt: đo `Tumor-Only Dice`, `All-Slices Dice`, `FMR`)**.
  - [ ] *(Thí nghiệm phụ tùy chọn)* So sánh khởi tạo encoder phân đoạn từ ImageNet gốc vs. từ trọng số Tác vụ A đã tinh chỉnh.
- [ ] **`[Mức 1/2]` Nghiệm thu Mốc `M3` & Viết Chương 3 — Phần 2 (`10/01/2027`):**
  - [ ] Chốt chính thức **1 mô hình Phân lớp tốt nhất** và **1 mô hình Phân đoạn tốt nhất** để đưa sang Tác vụ C và Web App.
  - [ ] Xuất `docs/m3_bao_cao_phan_doan.md` và hoàn thiện bản thảo **Chương 3 — Phần 2**.

---

## GIAI ĐOẠN 4: Tác vụ C — Truy xuất Ảnh MRI Tương tự CBIR với FAISS (Tuần 8–9 | `48h`)

### Tuần 8 (`11/01 – 17/01/2027` | `24,0h`) — Phương án A (Toàn ảnh) & Đối chứng `Zero-shot` vs `Fine-tuned`
- [ ] **`[Mức 1]` Xây dựng bộ trích xuất đặc trưng & chỉ mục `FAISS` (`cbir/extract.py`, `cbir/faiss_index.py`):**
  - [ ] Tái sử dụng các encoder từ Tác vụ A (bỏ lớp Linear phân loại), chuẩn hóa $L_2$ (`F.normalize(emb, p=2, dim=-1)`).
  - [ ] Xây dựng chỉ mục tìm kiếm chính xác **`faiss.IndexFlatIP`** trên CPU cho tập **`Gallery = Train`** (`2.151` ảnh trên Figshare) và truy vấn trên **`Query = Test`** (`455` ảnh trên Figshare).
  - [ ] Chèn chốt kiểm tra tự động `assert not (set(gallery_pids) & set(query_pids))` trước mọi phép đánh giá.
- [ ] **`[Mức 2]` Bổ sung 2 mốc đối chứng `Zero-shot Foundation Models`:**
  - [ ] Trích xuất embedding trực tiếp từ `DINOv2 ViT-S/14` (`384-dim` pretrained gốc) và `BiomedCLIP ViT-B/16` (`512-dim` pretrained gốc chưa tinh chỉnh) đưa vào cùng bảng so sánh.
- [ ] **`[Mức 1]` Bộ chỉ số đánh giá CBIR toàn diện (`cbir/metrics_cbir.py`):**
  - [ ] Tính `Precision@1`, `Precision@5`, `Precision@10`, `mAP` (trên toàn bộ danh sách xếp hạng `Gallery`), và **`Macro-mAP`** (trung bình theo từng loại u để khử lệch kích thước lớp).
  - [ ] Bổ sung chỉ số phân tích chuyên sâu: tùy chọn **`Top-K Unique Patients`** (mỗi `PID` trong Gallery chỉ giữ 1 lát đại diện cao điểm nhất) và tỷ lệ tương đồng diện tích vùng u ở Top-5.
  - [ ] Đo phân rã thời gian truy vấn thực tế (`ms/ảnh` trung bình trên 455 ảnh Query) tách riêng 4 chặng: *Tiền xử lý → Phân đoạn → Trích xuất Embedding → Tìm kiếm FAISS*.

### Tuần 9 (`18/01 – 24/01/2027` | `24,0h`) — Phương án B (ROI từ Mask Dự đoán), Phương án C (Hybrid) & Chốt `M4`
- [ ] **`[Mức 1]` Triển khai Phương án B1 — Cắt vùng khối u mở rộng (`cbir/roi_extractor.py`):**
  - [ ] Sinh **mask dự đoán** bằng mô hình phân đoạn tốt nhất đã chốt ở M3 (**tuyệt đối cấm chạm vào mask nhãn gốc của tập `test`**; đồng nhất dùng mask dự đoán cho cả `Gallery` để tránh lệch phân phối biên cắt, kèm 1 bảng kiểm tra phụ `Gallery GT vs Pred Mask`).
  - [ ] Từ ảnh `PNG` gốc độ phân giải cao (`512×512`), xác định khung bao vuông quanh vùng u dự đoán, nới rộng biên mô **`+20%`** (*augmented tumor region*), cắt và resize một lần duy nhất về `224×224`.
  - [ ] Cài đặt **cơ chế dự phòng (`Fallback`) bắt buộc**: nếu mask rỗng hoặc diện tích vùng u `< 0,1%` diện tích ảnh (hoặc dự đoán `No Tumor`), tự động chuyển sang vector **Phương án A (Toàn ảnh)** và ghi log tỷ lệ fallback.
  - [ ] Khảo sát độ nhạy tham số biên mở rộng `pad_ratio ∈ {0%, 15%, 20%, 25%}` trên tập **`val`** trước khi đánh giá cuối trên `test`.
  - [ ] *(Tùy chọn ngắn ~30 phút GPU)* Chạy biến thể `B1b`: fine-tune nhẹ encoder tốt nhất 5–10 epoch trên ảnh crop ROI của tập `train` để kiểm chứng giả thuyết lệch tỷ lệ (*scale shift*).
- [ ] **`[Mức 1/2]` Triển khai Phương án C — Hợp nhất Đa góc nhìn (`Hybrid Similarity Fusion`):**
  - [ ] Tính điểm kết hợp $S = \alpha \cdot S_A + (1 - \alpha) \cdot S_B$; quét tối ưu $\alpha \in [0.1, 0.9]$ (bước `0.05`) hoàn toàn trên tập **`val`** (`Gallery = Train`, `Query = Val`), sau đó cố định $\alpha^*$ để đánh giá trên `test`.
- [ ] **`[Mức 1]` Đóng gói kho chỉ mục cho Web App & Nghiệm thu Mốc `M4` (`24/01/2027`):**
  - [ ] Xuất bộ chỉ mục triển khai thực tế (`Gallery = Train + Val`) gồm `gallery_whole.faiss`, `gallery_roi.faiss` và `gallery_metadata.parquet`/`csv`.
  - [ ] Chạy kiểm định thống kê Wilcoxon / Paired Bootstrap giữa Phương án A, B và C; hoàn thành **Bảng C (CBIR)**, báo cáo `docs/m4_bao_cao_cbir.md` và hoàn tất trọn vẹn **Chương 3 (Phần 3)**.

---

## GIAI ĐOẠN 5: Xây dựng Hệ thống Ứng dụng Web Tích hợp 3 Tác vụ (Tuần 10–11 | `41h`)

### Tuần 10 (`25/01 – 31/01/2027` | `25,0h`) — Backend Microservice `FastAPI`
- [ ] **`[Mức 1]` Xây dựng dịch vụ suy luận `web/backend/` (`FastAPI`):**
  - [ ] Thiết kế `ModelManager` dạng **Singleton** nạp đúng 1 lần khi khởi động server (1 model Phân lớp/CBIR + 1 model Phân đoạn + chỉ mục `FAISS`), chạy trong `torch.inference_mode()` với `FP16` và giải phóng bộ nhớ đệm định kỳ.
  - [ ] Kiểm tra nghiêm ngặt đầu vào (định dạng `.png/.jpg/.tif/.mat`, kích thước tối thiểu, ảnh hỏng/toàn đen) và trả mã lỗi HTTP rõ nghĩa thay vì crash tiến trình.
  - [ ] Xây dựng các RESTful endpoints chuẩn hóa (có tài liệu `/docs` Swagger):
    - `GET /health`: trạng thái GPU, tên model đang nạp, mức VRAM chiếm dụng hiện tại.
    - `POST /predict`: trả về đồng bộ kết quả phân lớp (xác suất các lớp + cờ cảnh báo `low_confidence < 0.70`), ảnh `Grad-CAM++` (base64), mask phân đoạn (đã qua cổng lọc **`No-Tumor Gate`**: xóa mask nếu `P(No Tumor) > 0.85` và `area < 0.15%`), diện tích tương đối vùng u (`%`), danh sách `Top-K` ca tương tự (hỗ trợ chọn `A / B / C` và bật/tắt `Unique Patients`), phân rã thời gian suy luận (`ms`) và chuỗi **`disclaimer` y khoa bắt buộc**.
- [ ] **`[Mức 1]` Benchmark hiệu năng Backend & `[Mức 3]` Tùy chọn xuất `ONNX FP16`:**
  - [ ] Viết `web/benchmark_api.py` gửi 50 request liên tiếp đo độ trễ trung bình/P95 (`ms/ảnh`) và kiểm tra không rò rỉ VRAM trên RTX 3050.
  - [ ] *(`[Mức 3]` Tùy chọn nếu dư giờ)* Hợp nhất trọng số LoRA, xuất sang `ONNX FP16` (`opset=17`), kiểm định sai số đầu ra `< 1e-3` và không sụt giảm `Dice` đường biên.

### Tuần 11 (`01/02 – 07/02/2027` | `16,0h`) — Giao diện Người dùng & Chốt Mốc `M5` trước Tết (`04/02`)
- [ ] **`[Mức 1]` Xây dựng giao diện trực quan `web/frontend/` (`Streamlit` hoặc `React`):**
  - [ ] **Khu vực 1 — Tải ảnh & Điều khiển:** Upload ảnh MRI (kèm bộ 5 ảnh mẫu thử nhanh), chọn chế độ truy xuất (`Phương án A: Toàn ảnh`, `Phương án B: Vùng u ROI`, `Phương án C: Kết hợp`), chọn `Top-K` (`5` hoặc `10`), công tắc lọc *Mỗi bệnh nhân 1 ca đại diện*.
  - [ ] **Khu vực 2 — Kết quả Phân lớp & Phân đoạn:** Biểu đồ thanh xác suất dự đoán, hộp cảnh báo vàng nếu độ tin cậy `< 70%`, công tắc bật/tắt bản đồ nhiệt `Grad-CAM++`, thanh trượt chỉnh độ mờ chồng lớp mask (`0%–100%`) và chế độ chỉ vẽ đường viền contour vùng u.
  - [ ] **Khu vực 3 — Lưới Tra cứu `Top-K` Ca MRI Tương tự:** Hiển thị ảnh thu nhỏ, điểm `Cosine Similarity (%)`, nhãn bệnh lý chuẩn, mã `PID` và khung đối chiếu song song chi tiết ảnh Query với từng ca trong Gallery (kèm mask gốc của ca bệnh).
  - [ ] **Chân trang cố định (Footer Disclaimer):** Luôn hiển thị nổi bật câu khuyến cáo: *"Hệ thống chỉ phục vụ mục đích học tập và nghiên cứu thực nghiệm, không dùng để chẩn đoán hoặc điều trị y khoa."*
- [ ] **`[Mức 1]` Kiểm thử Ca biên, Viết Chương 4 & Nghiệm thu Mốc `M5` (`Thứ Năm 04/02/2027`):**
  - [ ] Chạy bộ test ca biên: ảnh không u, ảnh u rất nhỏ (kiểm tra tự động kích hoạt `Fallback` về Phương án A), ảnh độ phân giải lạ, tệp sai định dạng.
  - [ ] Viết hoàn chỉnh bản thảo **Chương 4** (*Thiết kế & Triển khai Hệ thống Ứng dụng Web*) kèm sơ đồ kiến trúc và ảnh chụp giao diện thật.
  - [ ] Demo trực tiếp chốt **Mốc `M5`** với GVHD trước ngày nghỉ Tết Nguyên Đán (`06/02/2027`).

---

## GIAI ĐOẠN 6: Tuần Đệm Bảo hiểm Dịp Tết Nguyên Đán (Tuần 12 | `12h`)

### Tuần 12 (`08/02 – 14/02/2027` | `12,0h`) — `Buffer 2 THẬT 100%`
- [ ] Nghỉ Tết Nguyên Đán tái tạo năng lượng; **tuyệt đối KHÔNG mở thêm mô hình mới hay thí nghiệm mới**.
- [ ] Xử lý dứt điểm mọi bug giao diện hoặc góp ý chỉnh sửa của GVHD từ buổi demo Mốc `M5`.
- [ ] Đóng băng 100% toàn bộ tệp kết quả CSV/JSON, trọng số mô hình và hình ảnh minh họa trong `outputs/`.

---

## GIAI ĐOẠN 7: Hoàn thiện Luận văn, Đóng gói Tái lập & Diễn tập Bảo vệ (Tuần 13–14 | `50h`)

### Tuần 13 (`15/02 – 21/02/2027` | `26,0h`) — Ghép nối Toàn văn Chương 1–5 & Kiểm toán Số liệu Báo cáo
- [ ] **`[Mức 1]` Hoàn thiện toàn văn báo cáo khóa luận:**
  - [ ] Viết **Chương 5** (*Kết luận, Giới hạn thực nghiệm — lát cắt 2D thiếu cường độ DICOM tuyệt đối & ngữ cảnh thể tích 3D — và Hướng phát triển*).
  - [ ] Viết mục **Thảo luận tổng hợp** sâu sắc (vai trò liêm chính dữ liệu `PID`, so sánh vùng mạnh/yếu của CNN hiện đại vs. Foundation Models, sự bổ trợ giữa vị trí giải phẫu toàn ảnh A và kết cấu cục bộ ROI B trong Phương án C).
  - [ ] Rà soát chéo 100% con số giữa văn bản, bảng biểu, chú thích hình và tệp log gốc trong `outputs/` (**0 số liệu mâu thuẫn, 0 số liệu không có log**).
  - [ ] Chuẩn hóa danh mục tài liệu tham khảo IEEE/APA, mục lục tự động, danh mục bảng và danh mục hình vẽ; gửi GVHD duyệt bản thảo hoàn chỉnh cuối cùng.

### Tuần 14 (`22/02 – 28/02/2027` | `24,0h`) — Đóng gói Sản phẩm, Slide & Diễn tập Phản biện
- [ ] **`[Mức 1]` Làm sạch kho mã nguồn tái lập cuối kỳ:**
  - [ ] Cập nhật `README.md` với lệnh chạy tái lập đầu–cuối cho cả 3 tác vụ và lệnh khởi động Web App (`FastAPI` + UI).
  - [ ] Kiểm tra chạy thử lại script suy luận và khởi động Web App từ môi trường sạch; gắn tag `v1.0-thesis-submission`.
- [ ] **`[Mức 1]` Quay Video Demo Dự phòng & Thiết kế Slide Bảo vệ:**
  - [ ] Quay video màn hình (2–3 phút, độ phân giải Full HD) trình diễn mượt toàn bộ luồng tải ảnh → phân lớp + Grad-CAM++ → phân đoạn + thanh trượt mask → truy xuất Top-K A/B/C để phòng sự cố máy chiếu/GPU tại phòng hội đồng.
  - [ ] Thiết kế bộ Slide thuyết trình cô đọng (**15–20 trang cho 15–20 phút**), ưu tiên sơ đồ trực quan, bảng kết quả in đậm thông số chính và hình ảnh phân tích lỗi thay vì nhiều chữ.
- [ ] **`[Mức 1]` Diễn tập Thuyết trình & Chuẩn bị Bộ Câu hỏi Phản biện Hội đồng:**
  - [ ] Tập nói bấm giờ 3 lần khớp khung 15–18 phút.
  - [ ] Chuẩn bị sẵn câu trả lời ngắn gọn, có số liệu dẫn chứng cho **5 câu hỏi phản biện trọng tâm**:
    1. *Vì sao Accuracy phân lớp đạt ~93–96% thay vì 99% như nhiều bài báo trên Kaggle?* (Dẫn chứng kiểm toán rò rỉ 95,5–100% + bảng đối chứng trực tiếp trên `ResNet-50`).
    2. *Vì sao không dùng `pHash` để lọc trùng ảnh MRI và vì sao phải xuất lại `PNG 8-bit`?* (Va chạm giả cấu trúc hộp sọ của `pHash` + khử *Source–Label Confound* `0,959` từ header JPEG).
    3. *Vì sao ở một số ca, Phương án B (cắt vùng u ROI) lại truy xuất kém hơn Phương án A (toàn ảnh)?* (Mất thông tin vị trí giải phẫu hố yên/màng cứng + lan truyền sai số mask ở u nhỏ → chứng minh vai trò của biên mở rộng `+20%`, cơ chế `fallback` và sự vượt trội của Phương án C `Hybrid`).
    4. *Làm thế nào huấn luyện được ViT/BiomedCLIP ~86M tham số và UPerNet trên laptop RTX 3050 6GB mà không giảm Batch Size hiệu dụng?* (Tổ hợp `AMP FP16` + `Loss FP32` + `Grad Accum = 32` + `Grad Checkpointing` + `LoRA r=8`, kéo VRAM đỉnh về `< 2,2 GB`).
    5. *Ứng dụng này có thể dùng để chẩn đoán lâm sàng tại bệnh viện ngay được không?* (Khẳng định rõ giới hạn lát cắt 2D 8-bit so với thể tích DICOM 3D đa chuỗi xung; định vị đúng vai trò công cụ học tập, nghiên cứu và tham khảo ca bệnh tương đồng).

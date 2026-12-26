# EXPERIMENT_PROGRESS.md — Nhật ký Bàn giao Thực nghiệm (`brain-mri-cbir`)

> Tệp bàn giao trạng thái thực nghiệm cho các phiên/model làm việc tiếp theo. Mọi số liệu dưới đây được trích trực tiếp từ tệp log và kết quả chạy thực tế, không ước lượng hay tự bịa.

---

## 1. Giai đoạn 01 — Kiểm toán & Xác định Phiên bản Bộ dữ liệu (`COMPLETED / CLOSED`)

- **Trạng thái:** **ĐÃ KẾT THÚC HOÀN CHỈNH** (`2026-12-20`)
- **Các script đã tạo:**
  1. `data/audit_dataset_v1.py` — Kiểm toán 11 hạng mục dữ liệu gốc, manifest, đường dẫn, mặt nạ và xuất `fig01`–`fig06` (đã sửa vĩnh viễn hàm `plot_fig06_duplicate_near_duplicate` để xác minh trực tiếp bằng Image ID + assert, cấm chọn theo PID).
  2. `data/verify_dedup_links.py` — Xác minh toàn bộ ma trận `6.000 × 3.064` NCC 8 hướng D4, xuất Top-10 cho `brisc2025_test_00026_gl_ax_t1` (`figshare_2380`, `NCC = 0,996644`), xuất bảng ánh xạ đầy đủ từng ảnh BRISC và tìm cạnh trực tiếp DINOv2 Lớp 3 (`1.408` cạnh).
  3. `data/audit_cross_source_stats.py` — Thống kê chi tiết `2.086` cặp `NCC ≥ 0,98`, tạo 4 ma trận giao thoa xuyên nguồn `Figshare × BRISC` (`split` & `split_2b`, NCC vs DINOv2, ảnh & PID), vẽ `fig07`, và phân rã tập hợp rời nhau `144 / 2.086 / 1.408 / 3.662`.
  4. `data/test_audit_visualization.py` — Kiểm thử tự động 4/4 `PASSED` đảm bảo NCC hiển thị luôn thuộc đúng hai Image ID được vẽ.
- **Các lệnh đã chạy (không sửa dữ liệu gốc hay `master_manifest.csv`):**
  ```powershell
  & "d:\Khóa luận tốt nghiệp\brain-mri-cbir\.venv\Scripts\python.exe" "d:\Khóa luận tốt nghiệp\brain-mri-cbir\data\audit_dataset_v1.py"
  & "d:\Khóa luận tốt nghiệp\brain-mri-cbir\.venv\Scripts\python.exe" -u "d:\Khóa luận tốt nghiệp\brain-mri-cbir\data\verify_dedup_links.py"
  & "d:\Khóa luận tốt nghiệp\brain-mri-cbir\.venv\Scripts\python.exe" "d:\Khóa luận tốt nghiệp\brain-mri-cbir\data\test_audit_visualization.py"
  & "d:\Khóa luận tốt nghiệp\brain-mri-cbir\.venv\Scripts\python.exe" -u "d:\Khóa luận tốt nghiệp\brain-mri-cbir\data\audit_cross_source_stats.py"
  ```
- **Tệp manifest đóng băng (SHA-256 khớp 100%):**
  `data/processed/master_manifest.csv` (`12.993` dòng, SHA-256 `202ce6468793a998d39d3a9401cb6ddef7000c5033cadf3e1ecf5457845314f2`).

### Tóm tắt Số liệu Thực tế đã Khóa
- **Bộ dữ liệu chính (`Figshare`, 3 lớp, T1-CE):** `3.064` ảnh / `233 PID` thật, 100% có mask hợp lệ. `split` (`70/15/15`): `2.151 train (162 PID) / 458 val (34 PID) / 455 test (37 PID)`, **0% rò rỉ PID thật**. Đã dùng cho 13 lượt chạy Tác vụ A trong `outputs/cls/`.
- **Bộ mở rộng (`BRISC 2025`, 4 lớp, T1-CE, chưa huấn luyện):** `6.000` ảnh gốc (`4.793` mask u, `1.207` `no_tumor` không mask, `0` PID gốc) → loại `144` trùng pixel L1 → `5.856` ảnh (`2.204` cụm giả-PID). `split` 2a: `1.587 / 304 / 992` (loại thêm `2.973` leak); `split_2b`: `4.138 / 838 / 880` (**0% rò rỉ mức cụm ước lượng**).
- **Bộ OOD (`LGG-FLAIR`, chưa chạy):** `3.929` lát (`1.373` có mask u, `2.556` mask rỗng) / `110 PID` thật, `split = ood_test`.
- **Thống kê `2.086` cặp `NCC ≥ 0,98` (BRISC ↔ Figshare):** `2.086` BRISC ID ↔ `1.333` Figshare ID ↔ `204` Figshare PID (`1.092` `hflip + rot0`, `994` `identity`; `2.083` trùng lớp, `3` lệch lớp `pituitary` vs `meningioma`; `0` sai lệch với manifest).
- **Phân rã tập hợp chính xác trên `6.000` ảnh BRISC (không cộng dồn trùng lặp):**
  - `A` (Trùng pixel L1) = `144` (giao với `2.086` NCC là `16` ảnh).
  - `D` (BRISC không trùng pixel liên kết về `226` PID Figshare) = **`3.662`** = `2.070` (trực tiếp L2 NCC) + `44` (gián tiếp L2 & trực tiếp L3) + `11` (chỉ gián tiếp L2) + `1.364` (mới trực tiếp L3 DINOv2; `44 + 1.364 = 1.408` cạnh trực tiếp L3) + `173` (mới gián tiếp L3).
  - Không liên kết Figshare (không trùng pixel): `2.194` ảnh (`144 + 3.662 + 2.194 = 6.000`).
- **Giao thoa xuyên nguồn:** Rất lớn (`Figshare Test` giao `BRISC Train` tới `184` ảnh NCC / `381` ảnh L3 trên `split_2b`) → **cấm gộp chung Figshare và BRISC**.

### Danh mục Kết quả Giai đoạn 1 (`outputs/thesis_experiments/01_dataset_audit/`)
- **Báo cáo cuối cùng (Tiếng Việt):** `final_dataset_audit_report_vi.md`
- **Báo cáo điều tra lỗi hình minh họa:** `dedup_investigation_report.md`
- **Báo cáo kiểm toán ban đầu:** `dataset_audit_report.md`
- **JSON tổng hợp:** `audit_summary.json`, `dedup_verification.json`, `cross_source_and_set_audit.json`, `stage1_addenda.json`
- **11 Bảng CSV (`tables/`):** `01_source_dedup_patients.csv` → `11_ncc_ge98_class_mismatch_3pairs.csv`
  - Bổ sung `10_brisc_unlinked_2194_breakdown.csv`: `2.194` ảnh BRISC chưa liên kết Figshare gồm `no_tumor: 1.197` (0 mask), `glioma: 556`, `meningioma: 375`, `pituitary: 66` (100% các lớp có u đều có mask hợp lệ).
  - Bổ sung `11_ncc_ge98_class_mismatch_3pairs.csv` & `figures/fig08_ncc_class_mismatch_3pairs.png`: 3 cặp lệch nhãn đều là `Figshare meningioma ↔ BRISC pituitary` (`figshare_229/16/230`, `NCC = 0,9982 / 0,9970 / 0,9890`, ghi nhận khách quan, không sửa nhãn).
- **8 Biểu đồ (`figures/`):** `fig01` → `fig08`.

---

## 2. Giai đoạn 02 — Đánh giá Mô hình Phân loại MRI Não (`COMPLETED`)

- **Ngày hoàn tất:** `2026-12-20`
- **Script mới tạo & đã chạy:**
  - `data/audit_stage1_addenda.py` (bổ sung cuối Giai đoạn 1)
  - `train/eval_stage2_classification.py` (đánh giá chính thức 3 checkpoint trên GPU RTX 3050, 95% Bootstrap CI theo PID, phân tích sai số & xuất 13 hình 300 DPI + SVG)
- **3 Checkpoint chính thức đã đánh giá (Figshare `split`: Val `458/34 PID`, Test `455/37 PID` — khớp `0,0000` sai lệch với số liệu tham chiếu):**
  - **ResNet-50** (`best_epoch=27`, `23,51M`, `90,01 MB`, `25,29 ms/ảnh` BS=1, `0,392 GB` VRAM): Val F1 `99,26%` → Test Acc **`89,89%`** *(95% CI: 79,95–96,78%)*, Test Macro-F1 **`88,54%`** *(75,79–96,10%)*, ROC-AUC `93,83%`, ECE **`0,0435`**.
  - **ConvNeXt-Tiny** (`best_epoch=29`, `27,82M`, `106,21 MB`, `27,27 ms/ảnh` BS=1, `0,505 GB` VRAM): Val F1 `99,21%` → Test Acc **`92,09%`** *(82,59–99,35%)*, Test Macro-F1 **`90,96%`** *(78,19–99,22%)*, ROC-AUC **`94,98%`**, ECE `0,0644`.
  - **Swin-Tiny** (`best_epoch=4`, `27,52M`, `105,06 MB`, `39,02 ms/ảnh` BS=1, `0,622 GB` VRAM): Val F1 `99,77%` → Test Acc **`89,89%`** *(80,27–97,20%)*, Test Macro-F1 **`88,39%`** *(75,90–96,63%)*, ROC-AUC `93,41%`, ECE `0,0707`.
- **Phát hiện trọng yếu (chi tiết trong `outputs/thesis_experiments/02_classification/OPUS_REVIEW.md`):**
  1. `Meningioma` khó nhất (F1 `80,56–87,62%`), cặp nhầm nhiều nhất là `Meningioma → Pituitary` (`61` lỗi/3 model).
  2. **5/37 bệnh nhân Test chiếm `84,38%` tổng lỗi**; riêng `fig_103673` (`meningioma`, `18` lát) bị cả 3 model đoán sai `18/18` (`42,2%` tổng lỗi Test) — giải thích chính khoảng cách Val–Test `~8–11%`.
  3. `val` và `test` dùng chung `eval_tf` trong `data/dataset.py#L252-L253` (không có lỗi transform).
  4. **Grad-CAM++ rỗng:** `ConvNeXt-Tiny` bị **`437/455` (`96,04%`)** CAM rỗng và `Swin-Tiny` bị **`24/455`** do `train/xai.py#L31-L39,L69-L76` (chưa sửa theo yêu cầu, đã bàn giao Opus xem xét).

### Đường dẫn kết quả Giai đoạn 2 (`outputs/thesis_experiments/02_classification/`)
- `classification_report_vi.md`, `OPUS_REVIEW.md`
- `classification_metrics.csv`, `per_class_metrics.csv`, `model_complexity.csv`, `patient_error_analysis.csv`, `validation_test_gap.csv`
- `tables/` (`01_checkpoint_inventory.csv`, `02_slice_per_patient_distribution.csv`, `03_reference_crosscheck.csv`)
- `predictions/` (`{resnet50,convnext_tiny,swin_tiny}_{val,test}.csv`, `all_models_test_comparison.csv`)
- `logs/stage2_eval_summary.json`
- `figures/` (`fig01`–`fig12` PNG 300 DPI + SVG, `fig13_error_analysis_mri_cases.png` — tổng `25` file).

---

## 3. Lưu ý Kỹ thuật & Bước tiếp theo cho Model kế tiếp

1. **Đọc ảnh an toàn với đường dẫn tiếng Việt trên Windows:** Luôn dùng `cv2.imdecode(np.fromfile(str(path), np.uint8), ...)` hoặc `PIL.Image` thay cho `cv2.imread(abs_path)`.
2. **Đánh giá OOD trên `LGG-FLAIR`:** Bắt buộc dùng cột `is_empty_mask` để phân biệt lát có u (`1.373`) và lát không u (`2.556`), không dùng `class_label` (vì tất cả 3.929 dòng đều ghi `glioma`).
3. **Bước tiếp theo (`Giai đoạn 2/3` — Tác vụ B: Phân đoạn khối u):**
   - Xây dựng `models/segmenters.py`, `train/losses_seg.py` (`BCE + Soft Dice` tính ngoài autocast ở `FP32`), `train/metrics_seg.py` (`Tumor-Only Dice`, `Mean IoU`, `HD95`) và `train/train_seg.py`.
   - Huấn luyện baseline **`ResNet-50 + U-Net`** trên `Figshare` (`split`: `2.151 / 458 / 455`) trước, quét ngưỡng $\tau \in [0.35, 0.65]$ trên `val`, khóa tập `test` chỉ đánh giá 1 lần cuối.


---

## Giai đoạn 3 — Phản biện khoa học & debug Grad-CAM++ (2026-12-20)

Thư mục: `outputs/thesis_experiments/03_scientific_review/` — `generalization_analysis.md`, `patient_103673_analysis.md`, `gradcam_debug_report.md`, `GRADCAM_RUNBOOK.md`, `patient_sensitivity.csv`, `paired_bootstrap_results.csv`, `overall_metric_views.csv`, `stats_summary.json`, `gradcam_debug/`.

- **Tổng quát hóa:** không có lỗi checkpoint selection / metric / preprocessing / leakage. Bỏ riêng `fig_103673` (phân tích độ nhạy) nâng Macro-F1 lên 93.05 / 95.84 / 93.06 (ResNet / ConvNeXt / Swin). Patient-level Macro-F1: 89.6 / 94.2 / 92.0. ConvNeXt xếp hạng 1 trong 37/37 lần LOPO.
- **Paired cluster bootstrap** (37 PID, B=10 000, seed 20261220): không cặp nào có CI 95% của chênh lệch loại trừ 0 (ConvNeXt−ResNet ΔF1 +2.43 [−2.56, +7.85]; ConvNeXt−Swin +2.57 [−1.38, +7.06]; ResNet−Swin +0.15 [−2.96, +3.00]).
- **fig_103673:** nhãn meningioma thống nhất giữa `.mat`, manifest và 37 ảnh BRISC liên kết; không thuộc 3 cặp xung đột. U nhỏ (1.06%) nằm ở đường giữa — hình học giống pituitary (giả thuyết shortcut, chưa kiểm chứng).
- **Grad-CAM++:** code đúng công thức (khớp bản float64, hook = autograd). Nguyên nhân gốc: ConvNeXt có LayerNorm sau pooling ⇒ Σ g·A ≡ 0 (định lý Euler); Swin dùng target layer không phải biểu diễn mà classifier đọc. Đã sửa `train/xai.py` (Swin → `backbone.norm`; ConvNeXt → hook σ-detach cho `head.norm`; cờ `--legacy-targets`). `tests/test_xai_gradcampp.py`: 3/3 PASS. **Chưa chạy lại trên Test** — Gemini chạy theo `GRADCAM_RUNBOOK.md`.
- Script mới: `train/stage3_patient_stats.py`, `train/stage3_patient_103673.py`, `train/xai_diagnose.py`. Không đổi manifest / split / checkpoint; không commit.


---

## Giai đoạn 3.1 — Post-Review Fixes & Final Grad-CAM++ Evaluation (2026-12-20)

- **Sửa logic liên kết BRISC của `fig_103673` (`train/stage3_patient_103673.py`, `patient_103673_verified.csv`):**
  - Tập A (`ncc_fig_pid == fig_103673`): `37` ảnh (có `1` ảnh dưới ngưỡng `brisc2025_train_02284_me_sa_t1`: `NCC=0.6038`, `DINOv2 cos=0.8569`, cụm `brisc_cl_00955` — **không liên kết hợp lệ**).
  - Tập B (`NCC >= 0.98`): `28` ảnh (`28/28 meningioma`).
  - Tập C (`patient_or_cluster_id == fig_103673` sau lớp 3, không trùng pixel): `36` ảnh (`36/36 meningioma`).
  - Phân rã rời nhau của tập C (`36`): `28` trực tiếp L2 `NCC >= 0.98` (26 có thêm `DINOv2 >= 0.965`, 2 chỉ NCC) + `8` trực tiếp L3 `DINOv2 >= 0.965` mới (`NCC ∈ [0.9507, 0.9791]`) + `0` gián tiếp qua cụm (`E = 0`), `0` trùng pixel (`F = 0`).
- **Tỷ lệ thu hẹp Val–Test gap khi tạm bỏ riêng `fig_103673` (số chưa làm tròn, không diễn giải nhân quả, không loại khỏi Test):**
  - ResNet-50: **42.15%** (`0.045195 / 0.107220`), ConvNeXt-Tiny: **59.05%** (`0.048708 / 0.082488`), Swin-Tiny: **41.06%** (`0.046708 / 0.113755`).
- **Bootstrap consistency (`train/stage3_patient_stats.py`):** Đã bổ sung đầy đủ 8 nhóm assert (Image ID duy nhất & đồng nhất, Patient ID đồng nhất, GT & class mapping đồng nhất, xác suất hữu hạn, tổng ≈ 1, argmax = pred_id) → **ALL ASSERTS PASSED**, kết quả paired cluster bootstrap giữ nguyên (`seed=20261220, B=10000`).
- **Sửa diagnostic & unit test Grad-CAM++ (`train/xai.py`, `train/xai_diagnose.py`, `tests/test_xai_gradcampp.py`):**
  - Cấu hình `legacy` vs `corrected` tách bạch hoàn toàn bằng `GradCAMPlusPlus(model, legacy_targets=...)` + context manager gỡ sạch hook kể cả khi có exception; assert không trùng hook và không có sigma-detach hook trong `legacy`; sửa đọc ảnh an toàn Unicode (`cv2.imdecode(np.fromfile(...))`).
  - `tests/test_xai_gradcampp.py`: **3/3 PASS**. Validation 18 ảnh: Formula Error `≤ 2.38e-6`, Forward Error `≤ 1.19e-7`.
- **Đánh giá chính thức Grad-CAM++ Legacy vs Corrected trên 455 ảnh Test (`train/stage3_gradcam_eval_test.py`):**
  - **Forward equivalence:** `0/455` ảnh đổi lớp dự đoán ở cả 3 mô hình (`max |Δlogit|`: ResNet `0.0`, Swin `0.0`, ConvNeXt `7.15e-7`).
  - **Empty CAM (455 ảnh):** ResNet `0 → 0`; ConvNeXt `437 (96.04%) → 0 (0.00%)`; Swin `24 (5.27%) → 0 (0.00%)`.
  - **Pointing Game / Energy in Mask (toàn bộ 455 ảnh, mức ngẫu nhiên `0.0167`):**
    - ResNet-50: `15.16% / 0.0851` (không đổi).
    - ConvNeXt-Tiny: `0.66% / 0.0040` (legacy) → **`31.65% / 0.0725`** (corrected, `modified_gradient_ln_sigma_detach`).
    - Swin-Tiny: `6.59% / 0.0310` (legacy `norm1`) → **`4.40% / 0.0315`** (corrected `backbone.norm`, `standard_autograd`).
  - Đã xuất đủ báo cáo tại `outputs/thesis_experiments/03_scientific_review/` (`gradcam_legacy/`, `gradcam_corrected/`, `gradcam_comparison.csv`, `gradcam_comparison_report_vi.md`, `figures/gradcam_compare_*.png`) và bản sao không định danh tại `docs/experiments/03_scientific_review/`. Chưa commit.

## Giai đoạn 4.1 — Global Image Retrieval · IMPLEMENTED / READY TO RUN

Figshare có 3.064 ảnh thuộc 233 PID (Train 2.151, Validation 458, Test 455). Đã kiểm tra gallery Train và query Validation tách biệt theo PID, image_id và h_pix. Pipeline FP32 xuất kết quả image-level và patient-diverse riêng cho từng encoder và baseline random.

8 unit test PASS. Smoke trên 30 ảnh Train và 6 ảnh Validation đã đo chiều vector ResNet-50 2048, ConvNeXt-Tiny 768, Swin-Tiny 768, DINOv2 384 và BiomedCLIP 512. Ba encoder đầu dùng checkpoint Figshare; hai encoder sau dùng pretrained frozen. Chưa chạy Validation đầy đủ, chưa chọn encoder, Test còn đóng.

Lệnh chạy, protocol và bàn giao ở `outputs/thesis_experiments/04_global_retrieval/STAGE4_{RUNBOOK,PROTOCOL,HANDOFF}.md`.

## Giai đoạn 4.2 — Full Global Retrieval Validation · `VALIDATION COMPLETED / PENDING SCIENTIFIC REVIEW` (2026-12-20)

- **Dữ liệu chính thức:** Gallery Train `2.151` ảnh (`162` PID), Query Validation `458` ảnh (`34` PID, `3` lớp), `0` giao PID/`image_id`/`h_pix`; `master_manifest.csv` giữ nguyên SHA-256; `smoke/` tách biệt; **chưa chạy Test**.
- **Kết quả Validation (Image-level, GPU RTX 3050 6GB, FP32, FAISS `IndexFlatIP` CPU):**
  - **ConvNeXt-Tiny** (`768d`): `P@1 = 0.9935`, `P@5 = 0.9935`, `P@10 = 0.9935`, `mAP = 0.9955`, `Macro-mAP = 0.9944`, `Patient-mAP = 0.9945`, `nDCG@10 = 0.9935`, Latency `20.90 ms`, VRAM `130.90 MiB` *(Patient-diverse `mAP = 0.9952`)*.
  - **ResNet-50** (`2048d`): `P@1 = 0.9935`, `P@5 = 0.9926`, `P@10 = 0.9926`, `mAP = 0.9919`, `Macro-mAP = 0.9904`, `Patient-mAP = 0.9655`, `nDCG@10 = 0.9926`, Latency `23.02 ms`, VRAM `101.26 MiB` *(Patient-diverse `mAP = 0.9927`)*.
  - **Swin-Tiny** (`768d`): `P@1 = 0.9956`, `P@5 = 0.9904`, `P@10 = 0.9902`, `mAP = 0.9919`, `Macro-mAP = 0.9889`, `Patient-mAP = 0.9865`, `nDCG@10 = 0.9908`, Latency `25.37 ms`, VRAM `133.18 MiB` *(Patient-diverse `mAP = 0.9897`)*.
  - **BiomedCLIP ViT-B/16** (`512d`, frozen): `P@1 = 0.8996`, `P@5 = 0.8742`, `P@10 = 0.8526`, `mAP = 0.5685`, `Macro-mAP = 0.5416`, `Patient-mAP = 0.5350`, `nDCG@10 = 0.8620`, Latency `27.67 ms`, VRAM `345.55 MiB` *(Patient-diverse `mAP = 0.6784`)*.
  - **DINOv2 ViT-S/14** (`384d`, frozen): `P@1 = 0.8362`, `P@5 = 0.8096`, `P@10 = 0.7832`, `mAP = 0.4732`, `Macro-mAP = 0.4478`, `Patient-mAP = 0.4501`, `nDCG@10 = 0.7952`, Latency `22.79 ms`, VRAM `96.66 MiB` *(Patient-diverse `mAP = 0.6110`)*.
  - **Random baseline**: `P@1 = 0.3472`, `P@5 = 0.3668`, `P@10 = 0.3697`, `mAP = 0.3641`, `Macro-mAP = 0.3348`, `Patient-mAP = 0.3408`, `nDCG@10 = 0.3673` *(Patient-diverse `mAP = 0.3770`)*.
- **Kiểm tra toàn vẹn:** `cbir.check_global --split val` (`PASS`, 6/6 OK), `cbir.visualize_global --split val` (`PASS`, 34 file PNG/SVG), xác minh độc lập embedding/L2/FAISS/mAP/SVG Top-5 đều **PASS**.
- **Sự cố kỹ thuật đã ghi nhận:** Chạy `--model all` một tiến trình trên Windows thoát mã `-1073740791` sau 2 encoder đầu; chạy từng encoder riêng rồi tổng hợp `--model all` hoàn tất sạch (`exit code 0`).
- **Ứng viên đề xuất theo protocol (chờ Codex phản biện Giai đoạn 4.3 trước khi khóa Test):** `convnext_tiny`.
- **Tệp báo cáo & tổng hợp:** `outputs/thesis_experiments/04_global_retrieval/{global_retrieval_report_vi.md,STAGE4_REVIEW_FOR_CODEX.md,stage4_run_summary.json}`, `val/summary.csv`, `val/figures/`.

## Giai đoạn 4.4.2 — Morphological Retrieval Evaluation · `IMPLEMENTED / READY FOR VALIDATION (PENDING PROTOCOL LOCK)` (2026-12-20)

- **Phiên bản protocol:** `4.4.2-v1` (`configs/morphology.yaml`, `seed = 20261220`, `random_repeats = 1000`, `bootstrap_repeats = 10000`). Phạm vi: tương đồng hình học đường bao khối u 2D (không khẳng định tương đồng lâm sàng, kích thước vật lý hay hình thái 3D; chấm mù bác sĩ nằm ngoài phạm vi bắt buộc hiện tại).
- **Tệp đã triển khai:** `cbir/{morphology_features,morphology_relevance,morphology_metrics,evaluate_morphology,check_morphology,visualize_morphology}.py`, `configs/morphology.yaml`, `tests/test_morphology.py`. Tái sử dụng trực tiếp cache FP32 L2 của 5 encoder từ Giai đoạn 4.2 trên CPU; GT mask chỉ vào bộ chấm, không thay đổi thứ hạng cosine của encoder.
- **Kiểm thử:**
  - `tests/test_morphology.py`: **6/6 PASS** (`0.107s`).
  - Train-only smoke test (`52` gallery / `6` query, `0` giao PID): `evaluate_morphology --split smoke` (`EXIT_CODE=0`), `check_morphology --split smoke` (`PASS`, `5 encoders, 52 gallery, 6 queries, 150 example ranks`), `visualize_morphology --split smoke` (`EXIT_CODE=0`, `9` hình PNG 300 DPI).
  - Đủ 12 biến thể độ nhạy × 2 chế độ gain (`continuous`, `graded`) × 2 chế độ xếp hạng (`image`, `patient_diverse`), kèm `random`, `random_uniform_pid`, `bootstrap.csv`, `leave_one_pid_out.csv`, `area_strata.csv`.
- **Kiểm soát phạm vi:** Chưa chạy Full Validation (khóa bởi `--protocol-locked` cho tới khi chốt quy tắc lựa chọn encoder); Tập Test còn đóng; `master_manifest.csv` giữ nguyên SHA-256.
- **Tài liệu bàn giao:** `outputs/thesis_experiments/04_4_morphology/{STAGE4_4_DECISIONS.md,STAGE4_4_TEST_REPORT.md,STAGE4_4_RUNBOOK.md,STAGE4_4_HANDOFF.md}`.

## Giai đoạn 4.3 — Scientific review · Đã phản biện trên Validation

- Kiểm toán đủ 458 query × 2.151 gallery cho năm encoder và baseline random ở hai chế độ. Không phát hiện giao PID/ID/hash pixel hoặc nhầm cache smoke. Chênh mAP NumPy float64 so với kết quả lưu dưới 0,000001; các ảnh gần hòa có thể đổi thứ hạng.
- ConvNeXt có 455/458 query AP=1 (31/34 PID hoàn hảo). Ba CI 95% chênh mAP giữa các encoder fine-tune đều chứa 0 (10.000 bootstrap PID ghép cặp). Giữ ConvNeXt chính, ResNet đối chứng; chưa khóa encoder cuối cùng.
- Đã chuyển đường chạy Windows `--model all` sang tiến trình con theo encoder. Chưa xác định nguyên nhân native crash. Báo cáo, kiểm toán, sáu biểu đồ, protocol đề xuất 4.4 và bàn giao ở `outputs/thesis_experiments/04_global_retrieval/scientific_review/`. Test còn đóng.

## Giai đoạn 4.4.1 — Morphological Retrieval Protocol Review · PENDING DECISION

Đã đối chiếu tài liệu khoa học và kiểm toán 2.151 ảnh/mask Train Figshare: tất cả 512×512, không mask rỗng, ba mask có hai thành phần, tất cả thiếu nhãn mặt phẳng. Không có sai khác pixel giữa PNG và MAT sau phép xuất quy định. Kỳ vọng nDCG@10 ngẫu nhiên trong lớp có trung vị 0,525–0,598 trên Train với gain liên tục đề xuất. Đây là kiểm tra độ phân biệt của thước đo, chưa phải kết quả encoder.

Sáu tài liệu tại `outputs/thesis_experiments/04_4_morphology/` xác định proxy hình học, endpoint chính nDCG@10 cùng lớp, baseline, kiểm soát ROI Oracle và chiến lược so đủ năm encoder. Sẵn sàng viết bộ chấm; chờ duyệt tiêu chí trước khi chạy Validation. Test đóng.

## Giai đoạn 4.4.2.1 — Final integrity fix · PROTOCOL LOCKED

Đã khóa `4.4.2.1-v1` và quy tắc Pareto hai trục. Checker NumPy đối chiếu kết quả với cache ở từng query và từng tổ hợp, kiểm cả baseline, summary, near-tie và NaN. Regression 8/8, smoke Train 52 gallery / 6 query / 5 encoder PASS. Đợt sửa này chưa chạy Full Validation và không mở Test. Bộ tài liệu bàn giao trong `docs/experiments/04_4_morphology/`. Kết quả tương lai ghi vào thư mục phiên bản riêng.


---

## Thực nghiệm Qua đêm (2026-12-26) — Retrain DINOv3 Trial 3, Kiểm toán HPO & Segmentation Baseline (`COMPLETED`)

- **Toàn vẹn dữ liệu & giao thức:** `master_manifest.csv` SHA-256 (`202ce646...`) giữ nguyên 100%; protocol lock `4.4.2.1-v1` PASS; `outputs/thesis_experiments/dinov3_hpo/study/best_config.json` (Trial 0 = D1 thắng chính thức v1.1) không thay đổi; tập **Test hoàn toàn đóng**.
- **Nhiệm vụ 1 — Retrain đối chứng DINOv3 Trial 3 (`outputs/thesis_experiments/dinov3_hpo/trial3_confirmatory/`):**
  - Huấn luyện độc lập với siêu tham số chính xác chưa làm tròn của Trial 3 (`backbone_lr=2.6733e-5`, `head_lr=5.5281e-5`, `wd=5.7317e-3`, `ld=0.6960`), Best Epoch `16/26`, Peak VRAM `1.435 GB`, thời gian `647.45 s`.
  - Official Validation (`458` ảnh / `34` PID): **Val Acc `99.78%`**, **Val Macro-F1 `99.72%`**, **Sem mAP `0.9986`** (Macro-mAP `0.9985`, P@1 `0.9956`), **Morph nDCG@10 `0.5842`** (PD nDCG@10 `0.5832`, Dist@10 `0.7838`). Global & Morphology Checker (`4.4.3-modern-v1`) đều **PASS**.
  - **Paired Cluster Bootstrap (34 PID, B=10.000):** `Trial 3 − D1` có Semantic mAP **`+0.001946`** (`95% CI [+0.000973, +0.003276]`, loại trừ 0) và Morph nDCG@10 `-0.004096` (`95% CI [-0.019810, +0.008613]`, chứa 0). Cả **DINOv3 D1** và **DINOv3 Trial 3** đều nằm trên biên Pareto và vượt trội **ConvNeXt V1**.
  - **Kiểm toán Optuna HPO:** Xác nhận Trial 0–2 có `0` intermediate values do `trial.report(...)` nằm sau điều kiện `trial.number >= 3`; Trial 3 (`step 6 = 0.9632`) trở thành ngưỡng median duy nhất khiến Trial 4–9 bị prune tại epoch 6.
- **Nhiệm vụ 2 & 3 — Segmentation Baseline `ResNet-50 + U-Net` (`outputs/thesis_experiments/04_5_segmentation/resnet50_unet/`):**
  - Module mới: `configs/segmentation.yaml`, `models/segmenters.py`, `train/losses_seg.py`, `train/metrics_seg.py`, `train/train_seg.py`, `train/predict_seg.py`, `tests/test_segmentation.py` (**7/7 PASS**). GPU Smoke Test **PASS** (`peak_vram=1.0024 GB`, `reload_diff=0.0`).
  - Huấn luyện đầy đủ (`tu-resnet50` + U-Net, `32.52M` params, `2.609` mask kiểm tra hợp lệ, Best Epoch `24/34`, Peak VRAM `1.6804 GB`, `1.198,51 s`, Latency BS=1 `26.36 ms`):
    - Tại ngưỡng mặc định `τ = 0.50`: Val Tumor-Only Dice = **`0.7576`**, Mean IoU = **`0.6625`**, HD95 = **`24.80 px`** (median `11.41 px`, `14` empty pred).
    - Tại ngưỡng chọn trên Validation `τ = 0.35` (`[0.35, 0.65]`): Val Tumor-Only Dice = **`0.7615`** (`Meningioma 0.8574`, `Pituitary 0.8251`, `Glioma 0.6721`), Mean IoU = **`0.6665`**, HD95 = **`25.51 px`** (median `11.18 px`, `13` empty pred), Patient Macro Dice = **`0.7586`**.
- **Nhiệm vụ 4 — Xuất dự đoán & Thiết kế ROI/Oracle:** Đã xuất mask nhị phân + probability map 16-bit (`512×512`) và metadata cho `2.151` Train (gắn nhãn tường minh `in_sample=True`, `28` empty) & `458` Val (`in_sample=False`, `13` empty), cùng `ROI_RETRIEVAL_PROTOCOL.md` và `ORACLE_FUSION_STUDY_DESIGN.md`. Báo cáo đầy đủ tại `OVERNIGHT_EXPERIMENT_REPORT.md`.

---

## Stage 4.5.1 — Segmentation Post-review Integrity Fix & Independent Audit · `PASS / READY FOR STAGE 4.6` (2026-12-26)

- **Phạm vi & tính toàn vẹn:** Kiểm toán độc lập toàn bộ mã nguồn và artifact Stage 4.5 (`resnet50_unet`, commit gốc `5b2d68c`). Không sửa `master_manifest.csv` (SHA-256 `202ce646...` giữ nguyên 100%), không đổi Morphology lock (`4.4.2.1-v1` PASS), không đổi Optuna HPO v1.1 (`best_trial=0`), không ghi đè artifact Stage 4.5 gốc hay checkpoint DINOv3, không mở tập Test, không tự ý commit/push.
- **Lỗi đã tái hiện & khắc phục:**
  - **Bug A (NumPy broadcasting):** Tái hiện `Dice = 1.5`, `IoU = 1.0` với mask `(1,3)` vs `(3,3)`. Đã chặn shape mismatch/broadcasting/non-2D/non-binary/NaN/Inf trong `compute_dice_iou()` và `compute_hd95()` (`train/metrics_seg.py`).
  - **Bug B (Thiếu/trùng/đảo thứ tự predictions):** Tái hiện `evaluate_probs_at_threshold()` chạy thành công trên `1/2` ảnh. Đã ràng buộc độ dài, cấm rỗng/trùng ID và đối chiếu từng `(image_id, PID)` với metadata.
  - **Bug C (NaN probability thành empty mask):** Đã từ chối NaN/Inf, giá trị ngoài `[0,1]` và threshold không hợp lệ trước resize/threshold.
  - **Chuẩn hóa binary mask (`data/binary_mask.py`, `data/dataset.py`):** Đọc an toàn Unicode giữ bit-depth, hỗ trợ đúng `bool`, `0/1`, `0/255`, từ chối trộn encoding và cấm thay GT bị thiếu của Figshare bằng mask rỗng. Kiểm toán toàn bộ `2.609` GT mask: 100% là `0/255`, `0/2.609` mask bị biến mất sau resize xuống `224×224`.
  - **Provenance & cache (`train/seg_provenance.py`, `train/predict_seg.py`, `train/train_seg.py`):** Ràng buộc SHA-256 checkpoint, config fingerprint, threshold, kiến trúc, precision và danh sách ID theo thứ tự; chặn fallback âm thầm sang summary mặc định hoặc ghi đè/tái dùng cache lệch fingerprint; sửa chia gradient accumulation theo số microbatch thực ở cửa sổ cuối epoch và loại GT rỗng khỏi tumor-only Dice ở `224×224`.
- **Kiểm toán độc lập (`train/check_segmentation.py`, `train/seg_replay.py`):**
  - Toàn bộ `2.609` ảnh (`2.151` Train / `162` PID + `458` Val / `34` PID, `0` giao PID/pixel-hash; phát hiện `15` ảnh Val kích thước gốc `256×256` và `443` ảnh `512×512`).
  - Đối chiếu `680.984.576` pixel probability uint16 vs binary mask ở `τ = 0.35`: `11` pixel khác nhau đều nằm trong biên lượng tử hóa `0.5/65535`, **`0` pixel không giải thích được**.
  - **Full FP32 Checkpoint Replay (`2.609/2.609` ảnh trên CUDA):** khớp tuyệt đối mọi PNG uint16 (`max_u16 = 0`, `differing_u16 = 0`) và mọi binary mask (`differing_mask = 0`), giải thích trọn vẹn `7` chênh lệch sơ bộ ở lưới ngưỡng khi chỉ đọc PNG lượng tử hóa.
  - **Metrics Validation (`458` ảnh, `τ = 0.35`) khớp 0 sai lệch:** Tumor-only Dice = **`0.761473`** *(95% CI PID bootstrap `[0.70393, 0.81373]`, Δ vs `0.50` = `+0.00391 [0.00165, 0.00638]`)*, Mean IoU = **`0.666488`** *(95% CI `[0.60495, 0.72499]`)*, Patient Macro Dice = **`0.758604`** *(95% CI `[0.68267, 0.82456]`)*, HD95 = **`25.5107 px`** mean / **`11.1803 px`** median (`445` ca hợp lệ, `13` ca empty pred = `NaN`; đơn vị pixel ảnh gốc). Empty predictions: Train `28` (tổng fallback `< 0.1%` hoặc rỗng: `38`), Val `13` (tổng fallback: `18`).
- **Kiểm thử hồi quy & Negative Controls:** `test_segmentation.py` (**7/7**), `test_segmentation_integrity.py` (**12/12**, phủ đủ 24 điều kiện đối chứng âm gồm mutant CSV/summary/metadata), `test_dinov3_hpo.py` (**6/6**), `test_modern_convnext.py` (**6/6**), `test_morphology.py` (**6/6**), `test_morphology_integrity.py` (**8/8**), `test_cbir_global.py` (**8/8**), `data/test_dataset.py` (**4/4**), GPU Smoke Test **PASS** (`VRAM = 1.0024 GB`, `reload_diff = 0.0`).
- **Quyết định cổng Go/No-Go:** **`PASS / READY FOR STAGE 4.6`** — **không cần retrain** baseline `ResNet-50 + U-Net`. Toàn bộ artifact audit tại `outputs/thesis_experiments/04_5_segmentation/4.5.1-integrity-v1/` (gồm `gate_decision.json`) và tài liệu quản lý tại `docs/experiments/04_5_segmentation/` (`STAGE4_5_1_{REVIEW,FIX_REPORT,TEST_REPORT,HANDOFF}.md`, `ROI_RETRIEVAL_PROTOCOL.md`, `ORACLE_FUSION_STUDY_DESIGN.md`). Chờ duyệt trước khi chuyển sang Stage 4.6.

---

## Đính chính & Pre-Stage 4.6 Hygiene Patch (2026-12-26)

Tag `stage4.5.1-accepted` đánh dấu trạng thái trước khi vá. Số liệu các mục trên giữ nguyên; xem mục "Đính chính 2026-12-26" cuối `OVERNIGHT_EXPERIMENT_REPORT.md` cho phần diễn giải thay thế (kết luận so sánh encoder, HPO, trạng thái Test, `morph_delta_random`).

| Commit | Nội dung |
|---|---|
| `2adb762` | Seed RNG Albumentations 2.x theo worker + `set_random_seed` khi `num_workers=0`; test so pixel giữa hai tiến trình, `num_workers = 0` và `2` (đối chứng âm: bỏ bản vá thì test FAIL) |
| `68e2068` | `train_cls.py`: bắt buộc `--eval-test` hoặc `--val-only` cho mọi mode (standard, leakage_control, dev_control, cv5, week3_suite), thiếu cờ báo lỗi trước khi train; chia loss đúng cho cửa sổ tích lũy cuối epoch ở `train_cls`, `dinov3_hpo`, `retrain_dinov3_trial3` |
| `05ffb3a` | `report_and_maybe_prune`: `trial.report` ở mọi epoch của mọi trial; study/output v2 mới, từ chối chạy lại v1.1 |
| `3f5d9d5` | `ORACLE_FUSION_STUDY_DESIGN.md` v2 (nested PID-CV, Δ_min chốt trước) và hiệu chỉnh `ROI_RETRIEVAL_PROTOCOL.md` |

Không train lại, không mở Test, không đổi `morphology_lock` `4.4.2.1-v1` và hai tài liệu được băm.
# EXPERIMENT_PROGRESS.md — Nhật ký Bàn giao Thực nghiệm (`brain-mri-cbir`)

> Tệp bàn giao trạng thái thực nghiệm cho các phiên/model làm việc tiếp theo. Mọi số liệu dưới đây được trích trực tiếp từ tệp log và kết quả chạy thực tế, không ước lượng hay tự bịa.

---

## 1. Giai đoạn 01 — Kiểm toán & Xác định Phiên bản Bộ dữ liệu (`DONE`)

- **Ngày thực hiện:** `2026-12-20`
- **Script mới tạo:** `data/audit_dataset_v1.py`
- **Lệnh đã chạy:**
  ```powershell
  & "d:\Khóa luận tốt nghiệp\brain-mri-cbir\.venv\Scripts\python.exe" "d:\Khóa luận tốt nghiệp\brain-mri-cbir\data\audit_dataset_v1.py"
  ```
- **Tệp dữ liệu kiểm chứng (không bị chỉnh sửa):**
  - `data/processed/master_manifest.csv` (`12.993` dòng)
  - SHA-256 xác minh: `202ce6468793a998d39d3a9401cb6ddef7000c5033cadf3e1ecf5457845314f2` (`match = True` với `master_manifest.csv.sha256` & `outputs/audit/leakage_audit.json`).

### Số liệu thực tế đã xác minh
1. **Bộ dữ liệu chính đang sử dụng:** `Figshare` (T1-CE, 3 lớp: `glioma=1.426`, `meningioma=708`, `pituitary=930`, tổng `3.064` ảnh / `233` PID thật, 100% có mask hợp lệ).
   - `split` (70/15/15 theo PID): **`2.151 train (162 PID) / 458 val (34 PID) / 455 test (37 PID)`**, `0` rò rỉ PID.
2. **Bộ dữ liệu mở rộng (chưa huấn luyện):** `BRISC 2025` (T1-CE, 4 lớp, `6.000` ảnh gốc, `4.793` mask u, `1.207` `no_tumor` không mask, `0` PID gốc).
   - Sau Lớp 1 SHA-256: loại `144` ảnh trùng pixel → còn `5.856` ảnh (`2.204` cụm giả-PID sau Lớp 3 DINOv2).
   - Giao thoa `BRISC ↔ Figshare`: **`3.662 / 5.856` ảnh BRISC (`62,53%`)** liên kết về **`226 / 233` PID của Figshare** (`2.070` qua Lớp 2 NCC ≥ 0,98; thêm liên kết qua Lớp 3 DINOv2 Cosine ≥ 0,965).
   - `split` (2a — giữ Test gốc, lọc rò rỉ): `1.587 train / 304 val / 992 test` (loại `144` dup + `2.973` leak), `0` giao cụm.
   - `split_2b` (tái chia 70/15/15 theo cụm): `4.138 train / 838 val / 880 test` (loại `144` dup), `0` giao cụm.
3. **Bộ dữ liệu đánh giá ngoài nguồn (OOD, chưa chạy):** `LGG-FLAIR` (`3.929` lát / `110` PID TCGA, `split=ood_test`, `1.373` lát có mask u và `2.556` lát mask rỗng, `0` giao PID với Figshare/BRISC).
4. **Kiểm tra đường dẫn & toàn vẹn file:** `12.993 / 12.993` ảnh và `11.786 / 11.786` mask tồn tại trên đĩa (`0` thiếu); mẫu giải mã kiểm chứng `300` ảnh đạt `0` lỗi đọc, `0` lệch kích thước, `0` lệch cờ `is_empty_mask`.
5. **Hiện trạng thực nghiệm các tác vụ:**
   - **Tác vụ A (Phân lớp):** Đã hoàn tất 13 lượt chạy trên **`Figshare`** trong `outputs/cls/` (3 họ chính trên `patient_disjoint_split`: `ResNet-50` Test Acc `89,89%` / F1 `88,54%`; `ConvNeXt-Tiny` Test Acc `92,09%` / F1 `90,96%`; `Swin-Tiny` Test Acc `89,89%` / F1 `88,39%`; kèm 5-fold CV, đối chứng rò rỉ và Grad-CAM++).
   - **Tác vụ B (Phân đoạn):** Chưa có script huấn luyện (`models/segmenters.py`, `train/train_seg.py`).
   - **Tác vụ C (CBIR):** Chưa có script (`cbir/` đang trống).
   - **Web App:** Đã dựng khung React + Node.js (`web/`) ở chế độ `Mock Mode`, chờ gắn FastAPI inference (`web/backend/`).

### Đường dẫn kết quả đã lưu (`outputs/thesis_experiments/01_dataset_audit/`)
- Báo cáo tổng hợp: `outputs/thesis_experiments/01_dataset_audit/dataset_audit_report.md`
- Báo cáo điều tra NCC & Lớp 3: `outputs/thesis_experiments/01_dataset_audit/dedup_investigation_report.md`
- JSON kiểm toán & xác minh:
  - `outputs/thesis_experiments/01_dataset_audit/audit_summary.json`
  - `outputs/thesis_experiments/01_dataset_audit/dedup_verification.json`
- Bảng CSV (`tables/`):
  - `01_source_dedup_patients.csv` → `05_actual_training_runs.csv`
  - `06_top10_brisc00026_vs_figshare.csv` (Top-10 cho `brisc2025_test_00026_gl_ax_t1`: Top-1 là `figshare_2380`, `NCC = 0,996644`)
  - `07_brisc_figshare_ncc_mapping.csv` (Bảng ánh xạ đầy đủ `6.000` ảnh BRISC → `matched_figshare_image_id`, `matched_figshare_pid`, `ncc_score`, `best_transformation`; xác minh `2.086/2.086` liên kết `NCC ≥ 0,98` khớp 100%, `0` lỗi PID, `max_diff = 0.0`)
- Biểu đồ (`figures/`):
  - `fig01_class_distribution.png` → `fig05_mri_mask_overlay.png`
  - `fig06_duplicate_near_duplicate_examples.png` *(đã vẽ lại bằng `data/verify_dedup_links.py` với đúng cặp ảnh khớp trực tiếp cho cả 3 lớp, kèm ảnh căn chỉnh & bản đồ sai khác tuyệt đối)*

### Ghi chú điều tra sự cố hình `fig06` (Đã khép lại)
- **Nguyên nhân:** Chỉ là lỗi chọn ảnh khi vẽ hình trong `audit_dataset_v1.py` (lấy `fig_same_pid.iloc[0]` → `figshare_2373`, thực tế chỉ có `NCC = 0,5265`, thay vì ảnh khớp thật `figshare_2380` có `NCC = 0,9966`).
- **Xác minh thuật toán & dữ liệu:** `build_manifest.py`, `dedup_utils.py`, `layer3_cluster.py`, `master_manifest.csv` và toàn bộ 13 lượt huấn luyện trước đó **không bị lỗi** và **không cần chạy lại**.

---

## 2. Vấn đề còn tồn tại & Lưu ý quan trọng cho Model tiếp theo

1. **Đường dẫn có dấu tiếng Việt trên Windows (`cv2.imread`):**
   - Thư mục gốc là `D:\Khóa luận tốt nghiệp\brain-mri-cbir`. `cv2.imread()` trên Windows sẽ **thất bại** nếu truyền đường dẫn tuyệt đối có dấu tiếng Việt (chỉ chạy ổn khi dùng đường dẫn tương đối từ thư mục gốc hoặc dùng `cv2.imdecode(np.fromfile(path, np.uint8), ...)`). Các script mới nên dùng `np.fromfile + cv2.imdecode` hoặc `PIL.Image` để an toàn tuyệt đối.
2. **Cột `class_label` của `LGG-FLAIR` trong `master_manifest.csv`:**
   - Toàn bộ `3.929` dòng `lgg_flair` đều ghi `class_label = "glioma"` (kể cả `2.556` lát có `is_empty_mask = True`). Khi đánh giá OOD phân đoạn (`Tumor-Only Dice` vs `All-Slices Dice` & `FMR`), bắt buộc lọc lát có u/không u dựa trên cột **`is_empty_mask`**, không dùng `class_label`.
3. **Không được gộp `Figshare` và `BRISC 2025` khi huấn luyện:**
   - `62,53%` ảnh `BRISC` trùng bệnh nhân với `Figshare` (`226/233 PID`). Hai nhánh phải luôn huấn luyện và đánh giá tách biệt; trên `BRISC` nên ưu tiên `split_2b` (`4.138/838/880`) vì `split` 2a bị lệch lớp nặng ở `pituitary` (chỉ còn `44 train / 7 val` sau khi lọc rò rỉ).
4. **Cột `source_dataset` bị `null` trong `summary.json` của các lượt `outputs/cls/` cũ:**
   - `train/train_cls.py` không ghi trường `source_dataset` ở top-level `summary.json` (tên nguồn chỉ nằm trong tên thư mục run và `config_snapshot.yaml`), cần lưu ý khi viết script tổng hợp tự động.
5. **Tệp đang sửa dở trong workspace (chưa commit):**
   - `train/benchmark_vram.py` có thay đổi cục bộ chưa commit; `data/audit_dataset_v1.py`, `EXPERIMENT_PROGRESS.md` và `outputs/thesis_experiments/01_dataset_audit/` chưa commit theo đúng yêu cầu.
6. **Bước tiếp theo theo lộ trình (`TASKS.md`):**
   - Bắt đầu **Giai đoạn 3 (Tác vụ B — Phân đoạn khối u)**: xây dựng `models/segmenters.py`, `train/losses_seg.py` (`BCE + Soft Dice` ép `FP32`), `train/metrics_seg.py` (`Tumor-Only Dice`, `Mean IoU`, `HD95`) và `train/train_seg.py` trên `Figshare` (`ResNet-50 + U-Net` baseline trước).

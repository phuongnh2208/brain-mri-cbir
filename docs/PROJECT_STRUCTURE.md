# Cấu trúc Dự án & Chức năng Từng Tệp (`brain-mri-cbir`)

> **Mục đích tài liệu:** Bản đồ toàn cảnh cấu trúc thư mục và chức năng của từng tệp trong dự án Khóa luận Tốt nghiệp *Hệ thống Phân lớp, Phân đoạn và Truy xuất Ảnh MRI U não Tương tự (CBIR)*.  
> **Ký hiệu trạng thái:**
> - *(Không gắn nhãn)*: Tệp/thư mục **đã hoàn thành và đang có sẵn** trên đĩa (Tuần 1–3).
> - `[T4–T11]`: Các module **theo thiết kế chuẩn** sẽ lần lượt triển khai từ Tuần 4 đến Tuần 11 (đồng bộ với `TASKS.md`).
> - `(gitignored)`: Dữ liệu/kết quả dung lượng lớn được lưu cục bộ, không đẩy lên Git.

---

## 1. Cây Thư mục Tổng thể (Kèm Tóm tắt Chức năng Ngay Sau Mỗi Tệp)

```text
brain-mri-cbir/
│
├── .agents/
│   └── rules/
│       └── mri_thesis_rules.md            # Quy tắc kỹ thuật & chống rò rỉ bắt buộc (đọc .mat, khóa Test, VRAM 6GB, chỉ số 3 tác vụ)
│
├── configs/
│   └── default.yaml                       # Cấu hình trung tâm duy nhất: đường dẫn, ánh xạ nhãn (0..3), tiền xử lý, siêu tham số 5 họ model, CBIR & Web
│
├── data/                                  # Tầng xử lý dữ liệu, kiểm toán rò rỉ 3 lớp & nạp dữ liệu huấn luyện
│   ├── raw/                               # (gitignored) Kho chứa 3 bộ dữ liệu MRI thô tải về từ nguồn gốc
│   │   ├── figshare/                      # 3.064 tệp .mat T1-CE của 233 bệnh nhân (nhãn loại u, mask nhị phân & mã cjdata.PID)
│   │   ├── brisc2025/                     # 6.000 ảnh T1-w (4 lớp) + 4.793 mask bác sĩ hiệu đính + manifest.csv gốc
│   │   └── lgg_flair/                     # 3.929 tệp .tif 3 kênh & mask FLAIR của 110 bệnh nhân TCIA (dùng kiểm chứng ngoại suy OOD)
│   │
│   ├── processed/                         # (gitignored) Kho dữ liệu sạch sau chuẩn hóa & bảng ánh xạ đóng băng
│   │   ├── images/                        # Ảnh PNG 8-bit không nén mất mát (cắt phân vị 1–99%, xóa sạch metadata JPEG, giữ nguyên khung gốc)
│   │   ├── masks/                         # Mặt nạ phân đoạn nhị phân PNG 8-bit (0 / 255) khớp kích thước 1–1 với ảnh gốc
│   │   ├── master_manifest.csv            # Bảng ánh xạ trung tâm đã khóa (12.993 dòng × 22 cột: PID/cụm, label_id, split, split_2b, fold5...)
│   │   └── master_manifest.csv.sha256     # Chữ ký băm SHA-256 niêm phong tính toàn vẹn của tệp master_manifest.csv
│   │
│   ├── check_figshare_mat.py              # Đọc tệp .mat Figshare (h5py/scipy), chuyển vị .T đúng giải phẫu & xuất lưới kiểm tra 10 cặp ảnh–mask
│   ├── inspect_datasets.py                # Khảo sát & in thống kê tổng quát số lát cắt, phân bố lớp, PID và kích thước gốc của cả 3 bộ dữ liệu
│   ├── dedup_utils.py                     # Thư viện lõi chống rò rỉ Lớp 1 (SHA-256 file/pixel, cắt viền đen, lưu PNG 8-bit) & Lớp 2 (NCC 8 hướng D4 128×128)
│   ├── test_dedup_utils.py                # Unit test kiểm tra tốc độ và độ chính xác bắt trùng (gồm 3 bản sao giả xoay/lật) trên 100 ảnh mẫu
│   ├── build_manifest.py                  # Pipeline toàn tập Lớp 1 + Lớp 2, truy vết PID Figshare, chia tập 70/15/15 + 5-fold & kiểm tra assert 0% rò rỉ
│   ├── layer3_cluster.py                  # Pipeline Lớp 3: trích xuất DINOv2 ViT-S/14 (384-dim), hiệu chuẩn ngưỡng Cosine (t*=0.965) & gom cụm giả-PID BRISC
│   ├── plot_m1_audit.py                   # Sinh bộ biểu đồ thống kê phân bố 3 nhánh dữ liệu & đường cong hiệu chuẩn kiểm toán rò rỉ cho Mốc M1 / Chương 2
│   ├── dataset.py                         # Class BrainMRIDataset & DataLoader đọc master_manifest.csv + Albumentations (cấm VerticalFlip) + assert PID
│   └── test_dataset.py                    # Kiểm thử kích thước tensor (B,3,224,224), chuẩn hóa mean/std và tính tất định của seed trong DataLoader
│
├── models/                                # Tầng định nghĩa kiến trúc 5 họ mô hình học sâu & Foundation Models
│   ├── classifiers.py                     # Factory khởi tạo 5 họ Phân lớp (ResNet-50, ConvNeXt-T, Swin-T, DINOv2, BiomedCLIP+LoRA) kèm hàm .extract_features()
│   └── segmenters.py                      # [T5–T7] Factory khởi tạo mô hình Phân đoạn (ResNet-50+U-Net, ConvNeXt/Swin+UPerNet kèm GC, DINOv2/BiomedCLIP+DPT)
│
├── train/                                 # Tầng huấn luyện, đo kiểm tài nguyên, đánh giá chỉ số, XAI & kiểm định thống kê
│   ├── benchmark_vram.py                  # Đo đỉnh VRAM thực tế (GB), kiểm tra dòng chảy gradient LoRA+GC & tốc độ ms/step của 8 cấu hình trên RTX 3050 6GB
│   ├── utils.py                           # Tiện ích cố định hạt giống toàn cục (seed_everything), quản lý thư mục log run & lưu git commit hash
│   ├── metrics_cls.py                     # Tính chỉ số Tác vụ A: Accuracy, Macro-Precision/Recall/F1, Per-class F1, ROC-AUC, ECE (15 bins) & Confusion Matrix
│   ├── train_cls.py                       # Vòng lặp huấn luyện Tác vụ A (AMP FP16, Grad Accum BS=32, Cosine Warmup, Early Stopping, 5-fold CV & đối chứng rò rỉ)
│   ├── xai.py                             # [T4] Trực quan hóa vùng chú ý giải thích mô hình: Grad-CAM++ (CNN/Swin) và Attention Rollout (ViT)
│   ├── losses_seg.py                      # [T5] Hàm mất mát tổ hợp BCEWithLogits + Batch-level Soft Dice (bắt buộc ép tính ở FP32 ngoài vùng autocast)
│   ├── metrics_seg.py                     # [T5] Tính chỉ số Tác vụ B: Tumor-Only Dice, Mean IoU, HD95 (lát có u) và All-Slices Dice, FMR (tập có lát không u)
│   ├── train_seg.py                       # [T5–T6] Vòng lặp huấn luyện Tác vụ B & quét ngưỡng nhị phân hóa tối ưu tau in [0.35, 0.65] trên tập val
│   ├── stat_tests.py                      # [T7] Kiểm định ý nghĩa thống kê McNemar, Paired Bootstrap và Wilcoxon signed-rank giữa các mô hình/phương án
│   └── eval_ood.py                        # [T7] Đánh giá khả năng tổng quát hóa ngoại suy ngoài miền (Zero-shot OOD) trên Nhánh 3 (LGG-FLAIR)
│
├── cbir/                                  # Tầng truy xuất ảnh MRI tương tự (Bài toán trọng tâm — Tác vụ C)
│   ├── extract.py                         # [T8] Trích xuất vector đặc trưng chuẩn hóa L2 từ encoder Tác vụ A & 2 mốc đối chứng Zero-shot (DINOv2, BiomedCLIP)
│   ├── roi_extractor.py                   # [T9] Cắt vùng khối u mở rộng (+20% biên mô) từ mask dự đoán (cấm dùng GT test) kèm cơ chế Fallback về Phương án A
│   ├── faiss_index.py                     # [T8–T9] Dựng chỉ mục tìm kiếm chính xác FAISS IndexFlatIP, hợp nhất Hybrid (S = alpha*S_A + (1-alpha)*S_B) & lọc Unique PID
│   └── metrics_cbir.py                    # [T8–T9] Tính Precision@1/5/10, mAP, Macro-mAP và phân rã độ trễ truy vấn thực đo theo 4 chặng (ms/ảnh)
│
├── web/                                   # Tầng ứng dụng Web tích hợp 3 tác vụ phục vụ trình diễn & tra cứu
│   ├── backend/
│   │   ├── model_manager.py               # [T10] Singleton nạp 1 lần model Phân lớp, Phân đoạn & chỉ mục FAISS ở chế độ PyTorch FP16 inference_mode (hoặc ONNX)
│   │   └── app.py                         # [T10] Máy chủ FastAPI (/health, /predict) tích hợp Grad-CAM++, cổng lọc No-Tumor Gate, cảnh báo <0.70 & disclaimer y khoa
│   ├── frontend/
│   │   └── app.py                         # [T11] Giao diện người dùng (Streamlit/React): tải ảnh, xem xác suất, trượt độ mờ mask, tra cứu Top-K A/B/C & so sánh ca bệnh
│   └── benchmark_api.py                   # [T10] Script bắn tải liên tiếp kiểm tra độ trễ API (ms/ảnh) và độ ổn định VRAM trên RTX 3050
│
├── docs/                                  # Hệ thống tài liệu thiết kế nguồn, báo cáo các mốc M1–M5 & hình vẽ khóa luận
│   ├── PROJECT_STRUCTURE.md               # Tài liệu hiện tại: bản đồ cây thư mục và tóm tắt chức năng từng tệp trong dự án
│   ├── m1_bao_cao_kiem_toan_du_lieu.md    # Báo cáo nghiệm thu Mốc M1: kết quả kiểm toán rò rỉ 3 lớp, bảng chia tập đóng băng & câu hỏi xin ý kiến GVHD
│   ├── figures/
│   │   └── m1/                            # Bộ 4 biểu đồ độ phân giải cao nhúng trong Báo cáo M1 & Chương 2 (được quản lý trong Git)
│   │       ├── fig0_figshare_check_10.png     # Đối chiếu trực quan 10 cặp ảnh–mask Figshare sau chuyển vị .T đúng chiều giải phẫu
│   │       ├── fig1_dataset_and_splits.png    # Quy mô phân bố lớp của 3 nhánh dữ liệu & tỷ lệ chia 70/15/15 theo PID trên Figshare
│   │       ├── fig2_leakage_audit_brisc.png   # Đường cong hiệu chuẩn ngưỡng Cosine Lớp 3 (t*=0.965) & đối sánh khử rò rỉ trên BRISC 2025
│   │       └── fig3_layer3_border_pairs.png   # Bằng chứng trực quan 12 cặp lát cắt biên trên BRISC được Lớp 3 phát hiện bổ sung sau Lớp 2
│   │   └── w3/                            # Bộ 3 biểu đồ thực nghiệm Tuần 3: đối chứng rò rỉ bệnh nhân & ma trận nhầm lẫn ResNet-50
│   │       ├── fig_week3_leakage_control.png  # Đối chứng hiệu năng & tỷ lệ lỗi quá tự tin giữa random_split, patient_split và 5-fold CV
│   │       ├── cm_resnet50_patient_split.png  # Confusion Matrix & Reliability Diagram (ECE) trên split chuẩn theo PID
│   │       └── cm_resnet50_random_split.png   # Confusion Matrix & Reliability Diagram (ECE) khi chia ngẫu nhiên lộ bệnh nhân
│   └── sources/                           # Bộ 3 tài liệu đặc tả gốc của đề tài khóa luận
│       ├── 01_ho_so_de_tai.md             # Mục tiêu, đóng góp, đặc tả kỹ thuật 3 tác vụ, bảng 5 họ mô hình 224×224 & ngân sách VRAM
│       ├── 02_chien_luoc_du_lieu.md       # Phả hệ các bộ MRI công khai, hệ quy chiếu 3 nhánh & thiết kế đường ống chống rò rỉ 3 lớp
│       └── 03_lo_trinh_va_moc_m1_m5.md    # Kế hoạch 14 tuần (326h), chiến lược phân tầng 3 mức, cổng Go/No-Go & 5 mốc nghiệm thu M1–M5
│
├── outputs/                               # (gitignored) Thư mục lưu tự động đầu ra thực nghiệm, trọng số, chỉ mục & nhật ký
│   ├── figshare_check_10.png              # Bản gốc ảnh kiểm tra 10 cặp ảnh–mask xuất từ check_figshare_mat.py
│   ├── vram_benchmark.csv                 # Bảng số liệu thực đo VRAM đỉnh (0,18–1,98 GB) và thời gian chạy (ms/step) của 8 cấu hình trên RTX 3050
│   ├── vram_benchmark.json                # Dữ liệu JSON chi tiết của benchmark VRAM kèm thông số GPU và phiên bản PyTorch/CUDA
│   └── audit/                             # Kết quả đầu ra từ đường ống kiểm toán dữ liệu Tuần 2
│       ├── leakage_audit.json             # Nhật ký JSON lưu toàn bộ thống kê Lớp 1, Lớp 2, bảng quét hiệu chuẩn Lớp 3 & ma trận chuyển đổi split
│       ├── m1_bao_cao_kiem_toan_du_lieu.html # Bản báo cáo Mốc M1 độc lập (nhúng sẵn 4 ảnh Base64) dùng mở trình duyệt / in PDF gửi GVHD
│       ├── fig1_dataset_and_splits.png    # Bản xuất gốc của biểu đồ thống kê tập dữ liệu và phân chia tập mẫu
│       ├── fig2_leakage_audit_brisc.png   # Bản xuất gốc của biểu đồ hiệu chuẩn Lớp 3 và xử lý rò rỉ BRISC 2025
│       └── fig3_layer3_border_pairs.png   # Bản xuất gốc của lưới 12 cặp lát cắt biên Lớp 3
│
├── .gitignore                             # Quy tắc loại trừ dữ liệu thô, ảnh xử lý, checkpoints nặng, .venv và .vscode khỏi Git
├── requirements.txt                       # Danh sách khóa cứng phiên bản các thư viện Python trong môi trường thực nghiệm (.venv)
├── TASKS.md                               # Checklist công việc chi tiết từng tuần cho toàn bộ 14 tuần khóa luận (326h)
└── README.md                              # Trang chủ dự án: tổng quan đề tài, khuyến cáo y khoa, hướng dẫn cài đặt & lệnh chạy nhanh
```

---

## 2. Tóm tắt Luồng Liên kết Dữ liệu Giữa Các Tệp

1. **Khởi nguồn cấu hình:** Mọi script trong `data/`, `models/`, `train/`, `cbir/` và `web/` đều đọc tham số từ tệp duy nhất **`configs/default.yaml`** (đảm bảo không lệch ánh xạ nhãn `0..3` hay kích thước chuẩn `224×224`).
2. **Đóng băng dữ liệu sạch (`Tuần 1–2`):** `data/raw/*` → qua **`build_manifest.py`** (gọi **`dedup_utils.py`**) và **`layer3_cluster.py`** → sinh kho ảnh `PNG 8-bit` cùng tệp khóa **`data/processed/master_manifest.csv`** và báo cáo **`outputs/audit/leakage_audit.json`**.
3. **Huấn luyện song nhiệm độc lập (`Tuần 3–7`):** **`dataset.py`** đọc `master_manifest.csv` cấp dữ liệu cho **`train_cls.py`** (dùng `classifiers.py`) và **`train_seg.py`** (dùng `segmenters.py` + `losses_seg.py`), xuất trọng số tốt nhất vào `outputs/`.
4. **Truy xuất CBIR (`Tuần 8–9`):** Trọng số Phân đoạn tốt nhất sinh mask dự đoán qua **`roi_extractor.py`**; trọng số Phân lớp tốt nhất trích vector đặc trưng qua **`extract.py`** → nạp vào **`faiss_index.py`** so sánh Phương án A, B và C.
5. **Phục vụ ứng dụng (`Tuần 10–11`):** **`web/backend/app.py`** nạp Singleton hai trọng số tốt nhất cùng chỉ mục `.faiss` để phục vụ giao diện **`web/frontend/app.py`**.

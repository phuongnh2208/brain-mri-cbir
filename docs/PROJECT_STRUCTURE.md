# Cấu trúc Dự án & Chức năng Từng Tệp (`brain-mri-cbir`)

> **Mục đích tài liệu:** Bản đồ toàn cảnh cấu trúc thư mục và chức năng của từng tệp hiện có trong dự án Khóa luận Tốt nghiệp *Hệ thống Phân lớp, Phân đoạn và Truy xuất Ảnh MRI U não Tương tự (CBIR)*.  
> **Phạm vi cập nhật:** Phản ánh chính xác trạng thái mã nguồn và thực nghiệm hiện tại (đã hoàn tất Giai đoạn 1–3.1, Giai đoạn 4.1–4.3 và khóa giao thức Giai đoạn 4.4.2.1; bỏ qua chi tiết thư mục `web/`).  
> **Ký hiệu trạng thái:**
> - *(Không gắn nhãn)*: Tệp/thư mục **đang có sẵn** trên đĩa.
> - `(gitignored)`: Dữ liệu thô/đã xử lý hoặc đầu ra thực nghiệm dung lượng lớn được lưu cục bộ, không đẩy lên Git.

---

## 1. Cây Thư mục Tổng thể (Kèm Tóm tắt Chức năng Từng Tệp)

```text
brain-mri-cbir/
│
├── .agents/
│   └── rules/
│       └── mri_thesis_rules.md            # Quy tắc kỹ thuật & chống rò rỉ bắt buộc (đọc .mat, khóa Test, VRAM 6GB, chỉ số các tác vụ)
│
├── configs/                               # Tầng cấu hình trung tâm và khóa giao thức thực nghiệm
│   ├── default.yaml                       # Cấu hình gốc: đường dẫn, ánh xạ nhãn (0..3), tiền xử lý, siêu tham số 5 họ model & CBIR
│   ├── retrieval.yaml                     # Cấu hình Global Image Retrieval (Giai đoạn 4.1–4.3: danh sách 5 encoder, batch_size, thư mục xuất)
│   ├── morphology.yaml                    # Cấu hình Morphological Retrieval (phiên bản 4.4.2.1-v1: cache embedding, seed, số lần lặp bootstrap/random)
│   └── morphology_lock.json               # Chữ ký SHA-256 niêm phong giao thức 4.4.2.1-v1 (khóa morphology.yaml, DECISIONS và PROTOCOL)
│
├── data/                                  # Tầng xử lý dữ liệu, kiểm toán rò rỉ 3 lớp, kiểm toán Giai đoạn 01 & DataLoader
│   ├── raw/                               # (gitignored) Kho chứa 3 bộ dữ liệu MRI thô tải về từ nguồn gốc
│   │   ├── figshare/                      # 3.064 tệp .mat T1-CE của 233 bệnh nhân (nhãn loại u, mask nhị phân & mã cjdata.PID)
│   │   ├── brisc2025/                     # 6.000 ảnh T1-w (4 lớp) + 4.793 mask hiệu đính + manifest gốc
│   │   └── lgg_flair/                     # 3.929 tệp .tif 3 kênh & mask FLAIR của 110 bệnh nhân TCIA (dùng kiểm chứng ngoại suy OOD)
│   │
│   ├── processed/                         # (gitignored) Kho dữ liệu sạch sau chuẩn hóa & bảng ánh xạ đóng băng
│   │   ├── images/                        # Ảnh PNG 8-bit không nén mất mát (cắt phân vị 1–99%, xóa metadata JPEG, giữ nguyên khung gốc)
│   │   ├── masks/                         # Mặt nạ phân đoạn nhị phân PNG 8-bit (0 / 255) khớp kích thước 1–1 với ảnh gốc
│   │   ├── master_manifest.csv            # Bảng ánh xạ trung tâm đã khóa (12.993 dòng: PID/cụm, class_label, split, split_2b, fold5...)
│   │   └── master_manifest.csv.sha256     # Chữ ký băm SHA-256 niêm phong tính toàn vẹn của tệp master_manifest.csv
│   │
│   ├── check_figshare_mat.py              # Đọc tệp .mat Figshare (h5py/scipy), chuyển vị .T đúng giải phẫu & xuất lưới kiểm tra 10 cặp ảnh–mask
│   ├── inspect_datasets.py                # Khảo sát & in thống kê tổng quát số lát cắt, phân bố lớp, PID và kích thước gốc của cả 3 bộ dữ liệu
│   ├── dedup_utils.py                     # Thư viện lõi chống rò rỉ Lớp 1 (SHA-256 file/pixel, cắt viền đen, lưu PNG 8-bit) & Lớp 2 (NCC 8 hướng D4)
│   ├── test_dedup_utils.py                # Unit test kiểm tra tốc độ và độ chính xác bắt trùng (gồm bản sao giả xoay/lật) trên 100 ảnh mẫu
│   ├── build_manifest.py                  # Pipeline Lớp 1 + Lớp 2 toàn tập, truy vết PID Figshare, chia tập 70/15/15 + 5-fold & xuất manifest
│   ├── layer3_cluster.py                  # Pipeline Lớp 3: trích xuất DINOv2 ViT-S/14 (384-dim), hiệu chuẩn ngưỡng Cosine (t*=0.965) & gom cụm BRISC
│   ├── plot_m1_audit.py                   # Sinh bộ biểu đồ thống kê phân bố 3 nhánh dữ liệu & đường cong hiệu chuẩn kiểm toán rò rỉ cho Mốc M1
│   ├── dataset.py                         # Class BrainMRIDataset & DataLoader đọc master_manifest.csv + Albumentations (cấm VerticalFlip) + assert PID
│   ├── test_dataset.py                    # Kiểm thử kích thước tensor (B,3,224,224), chuẩn hóa, cấm VerticalFlip & chống rò rỉ PID trong DataLoader
│   ├── audit_dataset_v1.py                # Kiểm toán toàn diện Giai đoạn 01 (11 hạng mục dữ liệu, manifest, mask) & xuất bảng/biểu đồ fig01–fig06
│   ├── verify_dedup_links.py              # Xác minh toàn bộ ma trận 6.000×3.064 NCC 8 hướng (L2) và cạnh trực tiếp DINOv2 (L3) giữa BRISC và Figshare
│   ├── audit_cross_source_stats.py        # Thống kê 2.086 cặp NCC ≥ 0,98, ma trận giao thoa xuyên nguồn Figshare × BRISC & phân rã tập hợp rời nhau
│   ├── audit_stage1_addenda.py            # Bổ sung Giai đoạn 01: phân bố 2.194 ảnh BRISC chưa liên kết Figshare & đối chiếu 3 cặp NCC ≥ 0,98 lệch nhãn
│   └── test_audit_visualization.py        # Kiểm thử tự động đảm bảo điểm NCC / Cosine hiển thị trên hình minh họa khớp đúng cặp Image ID
│
├── models/                                # Tầng định nghĩa kiến trúc mô hình học sâu & Foundation Models
│   └── classifiers.py                     # Factory khởi tạo 5 họ Phân lớp (ResNet-50, ConvNeXt-T, Swin-T, DINOv2, BiomedCLIP+LoRA) kèm .extract_features()
│
├── train/                                 # Tầng huấn luyện, đánh giá Phân lớp (Tác vụ A), XAI, phản biện thống kê & kiểm toán truy xuất
│   ├── benchmark_vram.py                  # Đo đỉnh VRAM thực tế (GB), kiểm tra dòng chảy gradient & tốc độ ms/step trên RTX 3050 6GB
│   ├── utils.py                           # Tiện ích cố định hạt giống toàn cục (seed_everything), quản lý thư mục run & trọng số lớp
│   ├── metrics_cls.py                     # Tính chỉ số Tác vụ A: Accuracy, Macro-P/R/F1, Per-class F1, ROC-AUC, ECE & vẽ Confusion/Reliability
│   ├── train_cls.py                       # Vòng lặp huấn luyện Tác vụ A (AMP FP16, Grad Accum, Early Stopping, standard / leakage_control / 5-fold CV)
│   ├── eval_cls.py                        # Đánh giá lại độc lập 1 checkpoint Tác vụ A trên split chuẩn theo PID (val + test) & xuất predictions CSV
│   ├── report_cls.py                      # Tổng hợp Bảng A so sánh mô hình và kết quả đối chứng từ các lượt chạy Figshare đã xác minh
│   ├── eval_stage2_classification.py      # Đánh giá chính thức Giai đoạn 02 cho 3 checkpoint (ResNet-50, ConvNeXt-Tiny, Swin-Tiny), Bootstrap CI & 13 hình
│   ├── stage3_patient_stats.py            # Giai đoạn 3/3.1: độ nhạy theo bệnh nhân (LOPO, bỏ fig_103673), metric mức bệnh nhân & paired cluster bootstrap
│   ├── stage3_patient_103673.py           # Giai đoạn 3/3.1: điều tra chuyên sâu PID fig_103673 (đối chiếu .mat, manifest và các ảnh BRISC liên kết)
│   ├── xai.py                             # Grad-CAM++ cài đặt thủ công (ResNet-50, ConvNeXt-Tiny + ln_sigma_detach, Swin-Tiny backbone.norm) & định lượng GT mask
│   ├── xai_diagnose.py                    # Chẩn đoán tách bạch legacy vs corrected Grad-CAM++ trên tập con Validation (18 ảnh, kiểm tra sai số công thức/forward)
│   ├── stage3_gradcam_eval_test.py        # Đánh giá chính thức Grad-CAM++ (Legacy vs Corrected) trên toàn bộ 455 ảnh Figshare Test
│   ├── audit_global_index.py              # Phát lại độc lập (read-only) các chỉ mục FAISS Validation đã lưu của Giai đoạn 4.2
│   ├── review_global_validation.py        # Phản biện khoa học Giai đoạn 4.3 từ artifact Train/Validation của Giai đoạn 4.2 (NumPy float64, bootstrap, biểu đồ)
│   └── report_global_validation.py        # Xuất các bảng Markdown tổng hợp kết quả kiểm toán & phản biện Validation Giai đoạn 4.3
│
├── cbir/                                  # Tầng truy xuất ảnh MRI tương tự (Tác vụ C: Global Retrieval & Morphological Retrieval)
│   ├── __init__.py                        # Khởi tạo gói cbir
│   ├── encoders.py                        # Nạp 1 encoder đóng băng FP32 (3 checkpoint fine-tune Figshare + 2 pretrained frozen DINOv2 & BiomedCLIP)
│   ├── extract.py                         # Trích xuất vector đặc trưng chuẩn hóa L2 & kiểm tra tách biệt gallery/query theo image_id, PID, h_pix
│   ├── faiss_index.py                     # Dựng chỉ mục tìm kiếm chính xác FAISS IndexFlatIP & phá hòa tất định theo image_id
│   ├── metrics_cbir.py                    # Tính chỉ số truy xuất mức ảnh & đa dạng bệnh nhân (P@1/5/10, mAP, Macro-mAP, Patient-mAP, nDCG@10)
│   ├── evaluate_global.py                 # Pipeline chính chạy đánh giá Global Image Retrieval (Giai đoạn 4.1–4.2) cho 5 encoder & random baseline
│   ├── check_global.py                    # Kiểm toán toàn vẹn embeddings, bảng ánh xạ ID, chỉ mục FAISS và bảng tổng hợp trước bàn giao
│   ├── verify_review_encoder.py           # Xác minh nguồn gốc trọng số Giai đoạn 4.2 bằng cách chạy lại 1 ảnh Validation từ checkpoint cục bộ
│   ├── visualize_global.py                # Sinh bộ biểu đồ đánh giá & minh họa Top-K truy xuất cho Global Image Retrieval
│   ├── morphology_lock.py                 # Xác minh chữ ký SHA-256 của giao thức 4.4.2.1-v1 (configs/morphology_lock.json) trước khi truy cập dữ liệu
│   ├── morphology_features.py             # Trích xuất đặc trưng hình học raster 2D từ ground-truth mask (chỉ dùng nội bộ trong bộ chấm điểm)
│   ├── morphology_relevance.py            # Định nghĩa độ liên quan hình thái (12 biến thể độ nhạy, gain liên tục & phân bậc) khớp trên tập Train
│   ├── morphology_metrics.py              # Tính chỉ số truy xuất hình thái (nDCG@5/10, distance@5/10, delta_random, random_headroom)
│   ├── evaluate_morphology.py             # Pipeline CPU đánh giá Morphological Retrieval (tái sử dụng cache embedding FP32 L2 từ Giai đoạn 4.2)
│   ├── morphology_audit.py                # Tham chiếu số học độc lập phục vụ kiểm toán toàn vẹn Morphological Retrieval
│   ├── check_morphology.py                # Đối chiếu từng truy vấn và từng tổ hợp kết quả hình thái với cache embedding gốc
│   └── visualize_morphology.py            # Sinh bộ biểu đồ kết quả và ví dụ trực quan cho Morphological Retrieval
│
├── tests/                                 # Bộ kiểm thử tự động (unit test & kiểm thử toàn vẹn)
│   ├── test_xai_gradcampp.py              # Unit/smoke test Grad-CAM++ trên Validation (công thức float64, bảo toàn forward, legacy vs corrected, gỡ hook)
│   ├── test_cbir_global.py                # Unit test đường ống Global Image Retrieval (chuẩn hóa L2, tách biệt PID, FAISS, chỉ số)
│   ├── test_morphology.py                 # Unit test hình học mask, hàm độ liên quan và chỉ số Morphological Retrieval
│   └── test_morphology_integrity.py       # Kiểm thử hồi quy & đối chứng âm (negative controls) cho bộ kiểm toán toàn vẹn Morphological Retrieval
│
├── web/                                   # Ứng dụng Web trình diễn (gồm frontend/, server/, README.md — không liệt kê chi tiết)
│
├── docs/                                  # Hệ thống tài liệu thiết kế nguồn, báo cáo các mốc, tài liệu giao thức & hình vẽ khóa luận
│   ├── PROJECT_STRUCTURE.md               # Tài liệu hiện tại: bản đồ cây thư mục và tóm tắt chức năng từng tệp trong dự án
│   ├── m1_bao_cao_kiem_toan_du_lieu.md    # Báo cáo nghiệm thu Mốc M1: kết quả kiểm toán rò rỉ 3 lớp và bảng chia tập đóng băng
│   ├── m2_bao_cao_phan_lop.md             # Báo cáo nghiệm thu Mốc M2: Bảng A so sánh 3 mô hình phân lớp trên Figshare
│   ├── experiments/                       # Bản sao tài liệu phản biện & giao thức thực nghiệm được quản lý trong Git
│   │   ├── 03_scientific_review/          # Phân tích tổng quát hóa, điều tra fig_103673, báo cáo & runbook Grad-CAM++, bảng CSV bootstrap/so sánh
│   │   └── 04_4_morphology/               # Bộ tài liệu giao thức đã khóa 4.4.2.1-v1 (DECISIONS, PROTOCOL, RUNBOOK, TEST_REPORT, HANDOFF)
│   ├── figures/                           # Hình vẽ độ phân giải cao dùng trong báo cáo & khóa luận (được quản lý trong Git)
│   │   ├── m1/                            # 4 biểu đồ Mốc M1 (fig0–fig3: kiểm tra .mat, phân bố tập dữ liệu, hiệu chuẩn Lớp 3, cặp biên BRISC)
│   │   ├── w3/                            # 3 biểu đồ Tuần 3 (đối chứng rò rỉ bệnh nhân & Confusion Matrix / ECE của ResNet-50)
│   │   └── w4/                            # 8 tệp biểu đồ & dữ liệu Grad-CAM++ Tuần 4 (so sánh 3 mô hình, lưới ca đúng/sai & định lượng GT mask)
│   └── sources/                           # Bộ 3 tài liệu đặc tả gốc của đề tài khóa luận
│       ├── 01_ho_so_de_tai.md             # Mục tiêu, đóng góp, đặc tả kỹ thuật các tác vụ, bảng 5 họ mô hình 224×224 & ngân sách VRAM
│       ├── 02_chien_luoc_du_lieu.md       # Phả hệ các bộ MRI công khai, hệ quy chiếu 3 nhánh & thiết kế đường ống chống rò rỉ 3 lớp
│       └── 03_lo_trinh_va_moc_m1_m5.md    # Kế hoạch 14 tuần (326h), chiến lược phân tầng, cổng Go/No-Go & 5 mốc nghiệm thu M1–M5
│
├── outputs/                               # (gitignored) Kho đầu ra thực nghiệm, trọng số, chỉ mục FAISS, báo cáo & nhật ký chạy
│   ├── figshare_check_10.png              # Ảnh kiểm tra 10 cặp ảnh–mask xuất từ check_figshare_mat.py
│   ├── vram_benchmark.{csv,json}          # Số liệu thực đo VRAM đỉnh (GB) và thời gian chạy (ms/step) của các cấu hình trên RTX 3050
│   ├── audit/                             # Đầu ra kiểm toán Mốc M1 (leakage_audit.json, báo cáo HTML độc lập & fig1–fig3)
│   ├── dedup_sample/                      # 100 ảnh mẫu Figshare dùng cho test_dedup_utils.py
│   ├── cls/                               # 13 thư mục lượt chạy huấn luyện Tác vụ A (ResNet-50, ConvNeXt-Tiny, Swin-Tiny, 5-fold, đối chứng rò rỉ) & logs
│   ├── thesis_experiments/                # Kho kết quả chuẩn hóa theo từng giai đoạn thực nghiệm
│   │   ├── 01_dataset_audit/              # Báo cáo tiếng Việt/Anh, JSON tổng hợp, 11 bảng CSV (tables/) và 8 biểu đồ (figures/) kiểm toán dữ liệu
│   │   ├── 02_classification/             # Báo cáo phân lớp, OPUS_REVIEW.md, bảng chỉ số/lỗi bệnh nhân, predictions/, tables/, logs/ & 25 hình
│   │   ├── 03_scientific_review/          # Phân tích tổng quát hóa, điều tra fig_103673, gradcam_legacy/corrected/debug, bootstrap & biểu đồ
│   │   ├── 04_global_retrieval/           # Embeddings, chỉ mục FAISS & báo cáo Global Retrieval (smoke/, val/, scientific_review/, logs/)
│   │   └── 04_4_morphology/               # Tài liệu thiết kế hình thái, train_smoke/, validation/, phiên bản khóa 4.4.2.1-v1/ & logs/
│   ├── finish_week4.py                    # Script tiện ích hoàn tất chuỗi đánh giá & báo cáo đợt Tuần 4
│   ├── recover_convnext_week4.py          # Script khôi phục/chạy bổ sung lượt ConvNeXt-Tiny đợt Tuần 4
│   └── run_week4.ps1                      # Script PowerShell điều phối chạy thực nghiệm đợt Tuần 4
│
├── .gitattributes                         # Quy tắc chuẩn hóa kết thúc dòng (LF/CRLF) trong Git
├── .gitignore                             # Quy tắc loại trừ dữ liệu thô, ảnh xử lý, outputs/, .venv và .vscode khỏi Git
├── EXPERIMENT_PROGRESS.md                 # Nhật ký bàn giao trạng thái thực nghiệm xuyên suốt các giai đoạn (Giai đoạn 1 → 4.4.2.1)
├── README.md                              # Trang chủ dự án: tổng quan đề tài, khuyến cáo y khoa, hướng dẫn cài đặt & lệnh chạy nhanh
├── requirements.txt                       # Danh sách khóa cứng phiên bản các thư viện Python trong môi trường thực nghiệm (.venv)
└── TASKS.md                               # Checklist công việc chi tiết theo lộ trình 14 tuần khóa luận
```

---

## 2. Sơ đồ & Tóm tắt Luồng Liên kết Dữ liệu Giữa Các Tệp

```mermaid
flowchart TD
    subgraph CFG["Cấu hình & Khóa giao thức"]
        C1["configs/default.yaml"]
        C2["configs/retrieval.yaml"]
        C3["configs/morphology.yaml + morphology_lock.json"]
    end

    subgraph S1["Giai đoạn 01 — Đóng băng & Kiểm toán Dữ liệu"]
        RAW["data/raw/ (Figshare, BRISC 2025, LGG-FLAIR)"]
        PREP["data/build_manifest.py + dedup_utils.py + layer3_cluster.py"]
        PROC["data/processed/ (images, masks, master_manifest.csv + SHA-256)"]
        AUD1["data/audit_dataset_v1.py, verify_dedup_links.py, audit_cross_source_stats.py, audit_stage1_addenda.py"]
        OUT1["outputs/thesis_experiments/01_dataset_audit/"]

        RAW --> PREP --> PROC --> AUD1 --> OUT1
    end

    subgraph S2["Giai đoạn 02 — Huấn luyện & Đánh giá Phân lớp (Tác vụ A)"]
        DS["data/dataset.py + models/classifiers.py"]
        TR["train/train_cls.py"]
        CLS["outputs/cls/ (13 lượt chạy & best_model.pt)"]
        EV2["train/eval_cls.py, report_cls.py, eval_stage2_classification.py"]
        OUT2["outputs/thesis_experiments/02_classification/ (predictions, metrics, 25 figures)"]

        DS --> TR --> CLS --> EV2 --> OUT2
    end

    subgraph S3["Giai đoạn 03 / 3.1 — Phản biện Thống kê & XAI (Grad-CAM++)"]
        ST3["train/stage3_patient_stats.py + stage3_patient_103673.py"]
        XAI["train/xai.py, xai_diagnose.py, stage3_gradcam_eval_test.py (+ tests/test_xai_gradcampp.py)"]
        OUT3["outputs/thesis_experiments/03_scientific_review/"]

        ST3 --> OUT3
        XAI --> OUT3
    end

    subgraph S4A["Giai đoạn 4.1–4.3 — Global Image Retrieval (Tác vụ C)"]
        GLB["cbir/evaluate_global.py (encoders, extract, faiss_index, metrics_cbir)"]
        CACHE["outputs/thesis_experiments/04_global_retrieval/val/ (FP32 L2 embeddings + FAISS)"]
        REV4["cbir/check_global.py, visualize_global.py + train/audit_global_index.py, review_global_validation.py, report_global_validation.py"]
        OUT4A["outputs/thesis_experiments/04_global_retrieval/scientific_review/"]

        GLB --> CACHE --> REV4 --> OUT4A
    end

    subgraph S4B["Giai đoạn 4.4.2.1 — Morphological Retrieval"]
        MOR["cbir/evaluate_morphology.py (morphology_lock, features, relevance, metrics)"]
        OUT4B["outputs/thesis_experiments/04_4_morphology/"]
        CHK4["cbir/morphology_audit.py, check_morphology.py, visualize_morphology.py (+ tests/test_morphology*.py)"]

        MOR --> OUT4B --> CHK4
    end

    WEB["web/ (Ứng dụng Web trình diễn — không chi tiết)"]

    %% Liên kết giữa các tầng
    C1 --> PREP
    C1 --> DS
    C2 --> GLB
    C3 --> MOR

    PROC --> DS
    PROC --> GLB
    PROC --> MOR

    OUT2 --> ST3
    CLS --> XAI
    PROC --> XAI

    CLS --> GLB
    CACHE --> MOR

    CLS -.-> WEB
    CACHE -.-> WEB
```

### Tóm tắt Luồng Xử lý

1. **Cấu hình & khóa giao thức:** Mọi script đọc cấu hình nền từ **`configs/default.yaml`**; riêng các thực nghiệm truy xuất đọc thêm **`configs/retrieval.yaml`** (Global Retrieval) và **`configs/morphology.yaml`** được niêm phong bởi **`configs/morphology_lock.json`**.
2. **Đóng băng & kiểm toán dữ liệu (`Giai đoạn 01`):** `data/raw/*` → qua **`build_manifest.py`** (gọi **`dedup_utils.py`**) và **`layer3_cluster.py`** → sinh kho ảnh/mask `PNG 8-bit` cùng **`data/processed/master_manifest.csv`** (khóa SHA-256). Bộ script **`audit_dataset_v1.py`**, **`verify_dedup_links.py`**, **`audit_cross_source_stats.py`**, **`audit_stage1_addenda.py`** kiểm toán độc lập toàn bộ dữ liệu vào `outputs/thesis_experiments/01_dataset_audit/`.
3. **Huấn luyện & đánh giá Phân lớp (`Giai đoạn 02`):** **`data/dataset.py`** đọc `master_manifest.csv` cấp dữ liệu cho **`train/train_cls.py`** (dùng **`models/classifiers.py`**), lưu 13 lượt chạy vào `outputs/cls/`. Sau đó **`eval_cls.py`**, **`report_cls.py`** và **`eval_stage2_classification.py`** đánh giá chính thức 3 checkpoint (`ResNet-50`, `ConvNeXt-Tiny`, `Swin-Tiny`) vào `outputs/thesis_experiments/02_classification/`.
4. **Phản biện khoa học & giải thích XAI (`Giai đoạn 03 / 3.1`):** **`stage3_patient_stats.py`** và **`stage3_patient_103673.py`** đọc dự đoán Giai đoạn 02 để phân tích độ nhạy mức bệnh nhân và paired cluster bootstrap; **`xai.py`**, **`xai_diagnose.py`**, **`stage3_gradcam_eval_test.py`** (kiểm thử bởi **`tests/test_xai_gradcampp.py`**) kiểm định và đánh giá Grad-CAM++ (`legacy` vs `corrected`) vào `outputs/thesis_experiments/03_scientific_review/`.
5. **Truy xuất ảnh tương tự — CBIR (`Giai đoạn 4.1–4.4.2.1`):**
   - *Global Retrieval:* **`cbir/evaluate_global.py`** (dùng **`encoders.py`**, **`extract.py`**, **`faiss_index.py`**, **`metrics_cbir.py`**) trích xuất embedding FP32 L2 của 5 encoder, lập chỉ mục FAISS và đánh giá; **`check_global.py`**, **`train/audit_global_index.py`**, **`train/review_global_validation.py`**, **`train/report_global_validation.py`** và **`cbir/visualize_global.py`** kiểm toán và phản biện trên Validation (`outputs/thesis_experiments/04_global_retrieval/`).
   - *Morphological Retrieval:* **`cbir/evaluate_morphology.py`** (kiểm tra khóa qua **`morphology_lock.py`**, tính hình học & độ liên quan qua **`morphology_features.py`**, **`morphology_relevance.py`**, **`morphology_metrics.py`**) tái sử dụng trực tiếp cache embedding từ Giai đoạn 4.2 trên CPU; **`morphology_audit.py`**, **`check_morphology.py`** và **`visualize_morphology.py`** đối chiếu toàn vẹn và vẽ biểu đồ (`outputs/thesis_experiments/04_4_morphology/`).
6. **Ứng dụng Web (`web/`):** Nằm tách biệt để trình diễn hệ thống, không đi sâu chi tiết trong tài liệu cấu trúc này.

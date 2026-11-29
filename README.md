# Brain MRI CBIR — Hệ thống Phân lớp, Phân đoạn và Truy xuất Ảnh MRI U não Tương tự

> **Khóa luận Tốt nghiệp:** *Nghiên cứu và xây dựng hệ thống truy xuất ảnh MRI não tương tự dựa trên đặc trưng toàn ảnh và vùng khối u*  
> **Định hướng kỹ thuật:** Deep Learning & Foundation Models (`224×224`) tối ưu trên **GPU NVIDIA RTX 3050 (6 GB VRAM)**  
> **Khung thời gian thực hiện:** `23/11/2026 – 28/02/2027` *(14 tuần — 326 giờ)*

> [!WARNING]
> **Khuyến cáo y khoa bắt buộc:** Hệ thống chỉ phục vụ mục đích học tập và nghiên cứu thực nghiệm, không dùng để chẩn đoán hoặc điều trị y khoa. Kết quả truy xuất được đánh giá theo nhãn loại khối u, không đại diện cho bằng chứng tương đồng lâm sàng hay phác đồ điều trị.

---

## 1. Giới thiệu Tổng quan

Kho mã nguồn này triển khai hệ thống phân tích và tra cứu ca bệnh ảnh cộng hưởng từ (MRI) sọ não theo hướng tiếp cận **tái lập có kiểm chứng** và **liêm chính dữ liệu**, giải quyết đồng thời 3 bài toán liên kết chặt chẽ:

| Tác vụ | Vai trò | Phương pháp & Mô hình | Chỉ số đánh giá chính |
| :--- | :--- | :--- | :--- |
| **Tác vụ A — Phân lớp**<br/>*(Classification)* | Bài toán hỗ trợ & nguồn trích xuất đặc trưng CBIR | 5 họ kiến trúc tại `224×224`: `ResNet-50`, `ConvNeXt-Tiny`, `Swin-Tiny`, `DINOv2 (ViT-S/14)`, `BiomedCLIP (ViT-B/16 + LoRA)` | `Accuracy`, `Macro-Precision/Recall/F1`, `Per-class F1`, `ECE`, `Confusion Matrix` + XAI (`Grad-CAM++`, `Attention Rollout`) |
| **Tác vụ B — Phân đoạn**<br/>*(Segmentation)* | Bài toán hỗ trợ xác định mặt nạ vùng khối u (ROI) | Huấn luyện độc lập lần 2 trên cùng encoder + `U-Net` / `UPerNet` / `DPT` với `BCE + Soft Dice Loss` (ép `FP32`) | `Tumor-Only Dice`, `Mean IoU`, `HD95` *(lát có u)*; `All-Slices Dice`, `FMR` *(tập có lát không u)* |
| **Tác vụ C — Truy xuất CBIR**<br/>*(Bài toán trọng tâm)* | Tìm kiếm `Top-K` ca MRI tương tự trong cơ sở dữ liệu | Tái dụng encoder Tác vụ A (+ đối chứng `Zero-shot`) → chuẩn hóa $L_2$ → **`FAISS IndexFlatIP`**; đối sánh **Phương án A (Toàn ảnh)** vs. **Phương án B (ROI `+20%` từ mask dự đoán)** vs. **Phương án C (Hybrid)** | `Precision@1/5/10`, `mAP`, `Macro-mAP`, phân rã độ trễ truy vấn (`ms/ảnh`) |

### Điểm nhấn phương pháp luận
- **Chống rò rỉ dữ liệu 3 lớp & Hệ quy chiếu 3 nhánh:** Xử lý triệt để tình trạng rò rỉ cấp bệnh nhân (95,5%–100% trên các tập chia mặc định công khai) bằng pipeline `SHA-256` kép → `NCC ≥ 0,98` bất biến 8 hướng truy vết `PID` → gom cụm đặc trưng `pseudo-patient cluster`, xuất `PNG 8-bit` sạch metadata và đóng băng `master_manifest.csv`.
- **Tối ưu hóa phần cứng RTX 3050 6GB:** Kết hợp `AMP FP16` + `Gradient Accumulation` (`Effective BS = 32` cố định) + `Gradient Checkpointing` + `PEFT / LoRA (r=8, alpha=16)`, đưa mức tiêu thụ bộ nhớ huấn luyện của toàn bộ 5 họ mô hình về vùng an toàn **`1,16–2,15 GB VRAM`**.
- **Ứng dụng Web tách tầng:** Backend `FastAPI` (`PyTorch FP16 inference_mode`, tùy chọn `ONNX Runtime FP16`) tích hợp cổng lọc `No-Tumor Gate`, cảnh báo độ không chắc chắn (`< 0,70`) và giao diện trực quan `Streamlit` / `React`.

---

## 2. Chỉ mục Tài liệu Thiết kế & Quy tắc Dự án

Toàn bộ đặc tả học thuật, quy tắc kỹ thuật và kế hoạch triển khai được chuẩn hóa trong các tệp tài liệu nội bộ dưới đây:

| STT | Tệp tài liệu | Nội dung trọng tâm |
| :---: | :--- | :--- |
| **1** | [`.agents/rules/mri_thesis_rules.md`](.agents/rules/mri_thesis_rules.md) | **Quy tắc cốt lõi bắt buộc:** Quy chuẩn đọc `.mat`, khóa tập `test`, chống rò rỉ `PID`, cấu hình VRAM 6GB, chỉ số 3 tác vụ và tiêu chuẩn mã nguồn. |
| **2** | [`docs/sources/01_ho_so_de_tai.md`](docs/sources/01_ho_so_de_tai.md) | **Hồ sơ đề tài:** Mục tiêu nghiên cứu, đặc tả kỹ thuật 3 tác vụ (A, B, C), bảng 5 họ mô hình tại `224×224` và mô hình hóa ngân sách VRAM. |
| **3** | [`docs/sources/02_chien_luoc_du_lieu.md`](docs/sources/02_chien_luoc_du_lieu.md) | **Chiến lược dữ liệu:** Kiểm toán phả hệ MRI công khai, đặc điểm 3 nhánh (`Figshare`, `BRISC 2025`, `LGG-FLAIR`) & quy trình chống rò rỉ 3 lớp. |
| **4** | [`docs/sources/03_lo_trinh_va_moc_m1_m5.md`](docs/sources/03_lo_trinh_va_moc_m1_m5.md) | **Lộ trình & Mốc kiểm duyệt:** Kế hoạch chi tiết 14 tuần (`326 giờ`), phân tầng mục tiêu 3 mức, cổng `Go / No-Go` và 5 mốc nghiệm thu `M1–M5`. |

---

## 3. Cấu trúc Thư mục Kho Mã nguồn

```text
brain-mri-cbir/
├── .agents/
│   └── rules/
│       └── mri_thesis_rules.md       # Quy tắc kỹ thuật & chống rò rỉ bắt buộc cho dự án
├── cbir/                             # Trích xuất embedding L2, lập chỉ mục FAISS IndexFlatIP & đánh giá A/B/C
├── configs/
│   └── default.yaml                  # Cấu hình tập trung (ánh xạ nhãn, đường dẫn, siêu tham số, seeds)
├── data/
│   ├── raw/                          # Dữ liệu gốc tải về (gitignored: figshare/, brisc2025/, lgg_flair/)
│   ├── processed/                    # Ảnh PNG 8-bit sạch & master_manifest.csv đã khóa split (gitignored)
│   ├── check_figshare_mat.py         # Đọc tệp .mat (h5py/scipy), chuyển vị .T & xuất ảnh kiểm tra 10 cặp
│   └── inspect_datasets.py           # Thống kê quy mô, phân bố lớp, PID và kích thước gốc 3 bộ dữ liệu
├── docs/
│   └── sources/                      # Bộ 3 tài liệu thiết kế nguồn của khóa luận
│       ├── 01_ho_so_de_tai.md
│       ├── 02_chien_luoc_du_lieu.md
│       └── 03_lo_trinh_va_moc_m1_m5.md
├── models/                           # Khởi tạo 5 họ kiến trúc Phân lớp & Phân đoạn (timm, smp, open_clip, peft)
├── outputs/                          # Checkpoints, logs CSV/JSON, biểu đồ XAI & kết quả thực nghiệm (gitignored)
├── train/
│   └── benchmark_vram.py             # Đo kiểm VRAM đỉnh thực tế & tốc độ step trên RTX 3050 6GB
├── web/                              # Backend FastAPI (/predict) & giao diện người dùng Streamlit / React
├── .gitignore
├── README.md
└── requirements.txt
```

---

## 4. Cài đặt Môi trường & Chuẩn bị Dữ liệu

### 4.1. Yêu cầu hệ thống
- **Hệ điều hành:** Windows 10/11 (PowerShell) hoặc Linux
- **Python:** `3.10.x`
- **GPU:** NVIDIA RTX 3050 6 GB VRAM (CUDA `12.1`, PyTorch `2.5.1+cu121`)
- **Thư viện chính:** `torch==2.5.1+cu121`, `timm==1.0.31`, `segmentation_models_pytorch==0.6.0`, `open_clip_torch==4.2.2`, `peft==0.21.3`, `faiss-cpu==1.16.0`, `albumentations==2.0.8`, `h5py==3.16.0`, `scikit-learn==1.7.2` *(lưu ý: không cài sớm `onnxruntime-gpu` ở giai đoạn huấn luyện để tránh xung đột thư viện CUDA)*.

### 4.2. Khởi tạo môi trường ảo (PowerShell)
```powershell
# Tạo và kích hoạt môi trường ảo .venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Cài đặt PyTorch CUDA 12.1 và toàn bộ thư viện theo phiên bản cố định
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

# Kiểm tra nhanh nhận diện GPU CUDA
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 4.3. Tổ chức thư mục dữ liệu thô (`data/raw/`)
Tải và giải nén 3 nguồn dữ liệu thực nghiệm vào đúng đường dẫn sau (đã được cấu hình bỏ qua trong `.gitignore`):

1. **Nhánh 1 — `Figshare` (Jun Cheng — Chuẩn vàng tách `PID`):**
   - Nguồn: [Figshare Brain Tumor Dataset (`DOI: 10.6084/m9.figshare.1512427`)](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427)
   - Đặt `3.064` tệp `.mat` vào `data/raw/figshare/` *(ánh xạ gốc: `1=meningioma`, `2=glioma`, `3=pituitary`; bắt buộc chuyển vị `.T` khi đọc)*.
2. **Nhánh 2 — `BRISC 2025` (Bộ chuẩn 4 lớp có mask hiệu đính):**
   - Nguồn: [BRISC 2025 Dataset](https://www.kaggle.com/datasets/briscdataset/brisc2025)
   - Đặt vào `data/raw/brisc2025/` (gồm `classification_task/` và `segmentation_task/`).
3. **Nhánh 3 — `LGG MRI Segmentation` (Kiểm chứng ngoại suy chuỗi xung FLAIR):**
   - Nguồn: TCIA / Kaggle LGG MRI Segmentation (`110` bệnh nhân, `3.929` lát cắt `.tif` và `*_mask.tif`)
   - Đặt vào `data/raw/lgg_flair/` *(chỉ dùng đánh giá ngoại suy OOD, tuyệt đối không trộn vào tập huấn luyện T1-CE)*.

---

## 5. Kiểm tra Nhanh Dữ liệu & Benchmark Phần cứng (Tuần 1)

Sau khi kích hoạt `.venv`, chạy các script kiểm định nền tảng từ thư mục gốc của dự án:

```powershell
# 1. Kiểm tra đọc & chuyển vị .mat Figshare, xuất ảnh đối chiếu 10 cặp ảnh–mask
python data/check_figshare_mat.py
# -> Kết quả lưu tại: outputs/figshare_check_10.png

# 2. Thống kê tổng quan số lượng ảnh, phân bố lớp, PID và kích thước gốc của cả 3 bộ dữ liệu
python data/inspect_datasets.py

# 3. Đo kiểm VRAM đỉnh thực tế (GB) và thời gian mỗi bước huấn luyện trên RTX 3050 6GB
python train/benchmark_vram.py
```

---

## 6. Nguyên tắc Tái lập & Liêm chính Khoa học

1. **Chia tập tuyệt đối theo bệnh nhân (`PID` / `pseudo-patient cluster`):** Mọi script chia tập, `DataLoader` và chỉ mục `FAISS` bắt buộc kiểm tra `assert` giao tập `PID` giữa `train`, `val`, `test` bằng rỗng.
2. **Khóa cứng tập `Test`:** Không sử dụng tập `test` để tinh chỉnh siêu tham số, chọn epoch dừng sớm, ngưỡng nhị phân hóa mask $\tau$ hay trọng số kết hợp $\alpha$. Trong đánh giá CBIR (`Gallery = Train`, `Query = Test`), Phương án B chỉ được cắt ROI từ **mask do mô hình phân đoạn dự đoán**, tuyệt đối không dùng mask nhãn gốc của tập `test`.
3. **Ghi nhận đầy đủ hồ sơ lượt chạy:** Mọi lượt huấn luyện đọc cấu hình từ `configs/*.yaml`, cố định `seed` (`random`, `numpy`, `torch`, `cudnn.deterministic=True`), và tự động lưu kèm tệp cấu hình, `commit hash`, `VRAM đỉnh (GB)` cùng thời gian chạy vào `outputs/` mà không ghi đè kết quả cũ.

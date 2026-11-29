# Lộ trình Thực hiện 14 Tuần (326h), Phân tầng 3 Mức & Mốc M1–M5

> **Khung thời gian triển khai:** `23/11/2026 – 28/02/2027` (14 tuần — 15 hạng mục công việc)  
> **Tổng quỹ thời gian dự kiến:** **326 giờ** (~23,3 giờ/tuần; đã cân đối lịch học, lịch thi cuối kỳ, công việc phụ và kỳ nghỉ Tết Nguyên Đán 2027)  
> **Vai trò tài liệu:** Tệp nguồn số 4 (`03_lo_trinh_va_moc_m1_m5.md`) — chuẩn hóa kế hoạch tác chiến 14 tuần, cơ chế quản trị rủi ro phân tầng 3 mức kèm cổng `Go / No-Go`, 5 mốc duyệt với GVHD (`M1–M5`) và lộ trình viết báo cáo cuốn chiếu.

---

## 1. Chiến lược Phân tầng Phạm vi 3 Mức & Quy tắc Cổng `Go / No-Go`

Để hóa giải rủi ro quá tải thực nghiệm trên GPU cá nhân RTX 3050 6GB trong bối cảnh trùng lịch thi học kỳ (cuối tháng 12/2026 – đầu tháng 01/2027) và kỳ nghỉ Tết Nguyên Đán (`06/02/2027`), toàn bộ phạm vi khóa luận được cấu trúc theo **3 tầng mục tiêu lũy tiến**. Mỗi tầng đều tạo ra một sản phẩm hoàn chỉnh, khép kín từ dữ liệu đến ứng dụng Web và báo cáo:

### 1.1. Ba mức độ hoàn thành khóa luận

| Phân tầng | Định vị mục tiêu | Phạm vi Dữ liệu | Phạm vi Mô hình (Tác vụ A & B) | Phạm vi CBIR (Tác vụ C) & Hệ thống Web |
| :--- | :--- | :--- | :--- | :--- |
| **Mức 1 — Tối thiểu**<br/>*(Core MVP — Bảo vệ an toàn)* | Đáp ứng đầy đủ & vượt chuẩn Hồ sơ đề tài đăng ký (`ResNet-18/U-Net`). Bảo vệ thành công ngay cả khi gặp sự cố thời gian. | **Nhánh 1 (`Figshare`)** chia tách nghiêm ngặt theo 233 `PID` + lọc trùng 3 lớp + `master_manifest.csv`. | **1 họ lõi:** `ResNet-50` (Phân lớp + thí nghiệm đối chứng rò rỉ) & `ResNet-50 + U-Net` (Phân đoạn). | So sánh **Phương án A (Toàn ảnh)** vs. **Phương án B (ROI +20% từ mask dự đoán)** trên `FAISS IndexFlatIP`. Web App `FastAPI + Streamlit/React` chạy `PyTorch FP16` ổn định + Báo cáo 5 chương. |
| **Mức 2 — Đủ tốt**<br/>*(Target — Trọng tâm khuyến nghị)* | Chuẩn mục tiêu chính của khóa luận: có chiều sâu đối sánh đa kiến trúc (CNN cổ điển, CNN hiện đại, ViT phân cấp) & kiểm định thống kê. | **Nhánh 1 (`Figshare`)** đầy đủ *(có thể mở rộng đánh giá chuẩn trên `BRISC 2025` nếu thuận lợi)*. | **3 họ kiến trúc:** `ResNet-50`, `ConvNeXt-Tiny`, `Swin-Tiny` cho cả Phân lớp và Phân đoạn (`U-Net`, `UPerNet`) + bản đồ giải thích `Grad-CAM++`. | Đối sánh A vs. B cho cả 3 encoder đã tinh chỉnh + **2 mốc đối chứng `Zero-shot`** (`DINOv2 ViT-S/14`, `BiomedCLIP ViT-B/16`) + kiểm định thống kê (`McNemar` / `Wilcoxon`) & phân tích 3–5 ca lỗi khó. |
| **Mức 3 — Nâng cao**<br/>*(Stretch — Xuất sắc nếu dư giờ)* | Đạt trọn vẹn thiết kế học thuật tối đa 5 họ mô hình, đa nhánh dữ liệu và kiểm chứng ngoại suy ngoài miền (OOD). | Đầy đủ **3 Nhánh:** `Figshare` + **`BRISC 2025` (4 lớp)** + ngoại suy OOD trên **`LGG-FLAIR` / `BraTS 2023`**. | **Đủ 5 họ kiến trúc:** Bổ sung fine-tune `DINOv2 ViT-S/14` (Partial FT / LoRA) & `BiomedCLIP ViT-B/16` (LoRA `r=8`) cho Phân lớp và gắn decoder `DPT` cho Phân đoạn + `Attention Rollout`. | Bổ sung **Phương án C (`Hybrid Fusion` A+B)**, khảo sát nhạy biên đệm ROI (`0% / 15% / 20% / 25%`), cổng `No-Tumor Gate` 4 lớp và tùy chọn xuất **`ONNX Runtime FP16`**. |

### 1.2. Hai cổng kiểm soát tự động `Go / No-Go` (Bảo vệ đường găng dự án)

```mermaid
flowchart TD
    START["Triển khai Tuần 1–4<br/>(Xử lý dữ liệu & Tác vụ A)"] --> G1{"Cổng Go/No-Go 1<br/>Hết Tuần 4 (20/12/2026)"}
    G1 -->|"Đạt 3 họ CNN/Swin<br/>& quỹ giờ ≥ 25h/tuần"| CONT["Giữ Mức 2 làm nền,<br/>mở cơ hội thử Mức 3 ở Tuần 7"]
    G1 -->|"Chưa xong 3 họ Cls HOẶC<br/>quỹ giờ < 25h/tuần"| CUT3["CẮT BỎ MỨC 3<br/>(Bỏ train DINOv2/BiomedCLIP, BRISC, OOD)<br/>Dồn 100% lực hoàn tất Mức 2"]
    CONT --> G2{"Cổng Go/No-Go 2<br/>Hết Tuần 6 (03/01/2027)"}
    CUT3 --> G2
    G2 -->|"Đã xong ≥ 3 họ Seg"| M23["Tiếp tục CBIR & Web App<br/>ở Mức 2 / Mức 3"]
    G2 -->|"Chưa xong ResNet-50 Cls<br/>+ ResNet-50 U-Net Seg"| CUT1["CẮT XUỐNG MỨC 1 (TỐI THIỂU)<br/>Dừng mọi model khác, chỉ dùng ResNet-50<br/>bảo vệ tuyệt đối CBIR (T8–9) & Web (T10–11)"]
```

- **Cổng `Go / No-Go 1` — Kích hoạt cuối Tuần 4 (`20/12/2026`):**
  - *Điều kiện `No-Go`:* Chưa huấn luyện xong bộ 3 `ResNet-50 + ConvNeXt-Tiny + Swin-Tiny` cho Tác vụ A **HOẶC** quỹ thời gian thực tế tụt xuống `< 25 giờ/tuần` (do phát sinh lịch dạy học/việc phụ).
  - *Hành động:* Cắt bỏ hoàn toàn các hạng mục huấn luyện Mức 3 (`DINOv2`, `BiomedCLIP`, `BRISC`, `OOD`); chỉ giữ tối đa 2 mốc trích xuất `Zero-shot` không cần train ở Tác vụ C và dồn toàn bộ tài nguyên cho 3 mô hình CNN/Swin.
- **Cổng `Go / No-Go 2` — Kích hoạt cuối Tuần 6 (`03/01/2027`):**
  - *Điều kiện `No-Go`:* Chưa hoàn thành cặp baseline `ResNet-50` Phân lớp + `ResNet-50 + U-Net` Phân đoạn.
  - *Hành động:* Hạ ngay xuống **Mức 1 (Tối thiểu)**; dừng mở rộng mô hình mới để bảo vệ tuyệt đối tiến độ xây dựng chỉ mục CBIR (Tuần 8–9) và hoàn thiện Web App trước kỳ nghỉ Tết (Tuần 10–11).

---

## 2. Kế hoạch Chi tiết 14 Tuần (Tổng quỹ giờ: 326 Giờ)

> [!TIP]
> **Các hiệu chỉnh thực chiến quan trọng so với bản phác thảo lý thuyết ban đầu:**
> 1. **Loại bỏ `onnxruntime-gpu` khỏi môi trường Tuần 1** để tránh xung đột thư viện CUDA/cuDNN sớm; Backend FastAPI ở Tuần 10 mặc định dùng `PyTorch FP16 (torch.inference_mode)` cực kỳ ổn định, còn xuất `ONNX FP16` được chuyển thành tùy chọn tối ưu thêm.
> 2. **Chia nhỏ Tuần 5 thành `Tuần 5a` + `Tuần 5b` và hạ tải Tuần 6 (`18h`)** để thích ứng với lịch thi học kỳ dự kiến (`28/12`, `29/12`, `06/01`), tận dụng chạy huấn luyện phân đoạn qua đêm.
> 3. **Thiết lập 2 tuần đệm bảo hiểm thực sự:** `Tuần 7` (**Buffer 1** kết hợp kiểm định thống kê & chốt model) và `Tuần 12` (**Buffer 2 thật 100%** trùng dịp nghỉ Tết Nguyên Đán `08/02 – 14/02/2027`, tuyệt đối không nhét thêm thí nghiệm mới).

### 2.1. Bảng phân bổ 14 tuần (15 hạng mục — 326 giờ)

| Tuần | Thời gian | Mục tiêu trọng tâm | Nội dung công việc chi tiết | Sản phẩm bàn giao (Deliverables) | Phân tầng | Giờ (h) | Rủi ro & Giải pháp dự phòng |
| :--- | :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| **Tuần 1** | `23/11 – 29/11/2026` | Setup môi trường & Khảo sát dữ liệu | Cài `.venv`, PyTorch+CUDA nhận RTX 3050, `timm`, `smp (v0.6.0)`, `open_clip`, `peft`, `faiss-cpu`, `albumentations` *(bỏ `onnxruntime-gpu`)*. Tải `Figshare (.mat)`, `BRISC 2025`, `LGG-FLAIR`. Viết script đọc & chuyển vị `.T` ma trận `.mat` (kiểm tra trực quan 10 cặp). Chạy `benchmark_vram.py` đo VRAM đỉnh thực tế; viết thử module SHA-256 & NCC 8 hướng. | Repo Git chuẩn + `.agents/rules/`; ảnh kiểm tra `figshare_check_10.png`; bảng VRAM thực đo trên RTX 3050. | Mức 1 *(Tối thiểu)* | **37,0** | Lỗi CUDA hoặc đọc ngược trục `.mat` → kiểm tra `assert image.shape == mask.shape` và overlay trực quan. |
| **Tuần 2** | `30/11 – 06/12/2026` | Lọc rò rỉ 3 lớp & Đóng băng Split (**M1**) | Chạy pipeline lọc trùng 3 lớp: `SHA-256` (file + pixel cắt viền) → `NCC ≥ 0,98` 8 hướng truy vết `PID` → gom cụm embedding giả-PID. Chia `Figshare` `70/15/15` theo `PID`, khóa cứng tập `Test`. Xuất PNG 8-bit sạch xóa metadata. Viết nháp Chương 1 & Chương 2. | `master_manifest.csv` đóng băng; `assert` giao tập `PID` bằng rỗng; Báo cáo kiểm toán rò rỉ (**M1**). | Mức 1 *(Tối thiểu)* | **25,0** | Tính NCC chậm trên CPU → đưa khung bao nhu mô về `128×128` trước khi quét 8 hướng. |
| **Tuần 3** | `07/12 – 13/12/2026` | Tác vụ A — Baseline `ResNet-50` & Đối chứng rò rỉ | Dựng khung huấn luyện chuẩn (`224×224`, `AMP FP16`, `Grad Accum` giữ `Effective BS=32`, `Early Stopping` theo `val Macro-F1`, khóa `seed`/YAML). Huấn luyện `ResNet-50` (5-fold CV theo `PID`) + chạy thí nghiệm đối chứng chia ngẫu nhiên vs. chia theo bệnh nhân. | Khung train tái lập; checkpoint `ResNet-50`; bảng `Acc, Macro-F1, ECE, CM` & bảng đối chứng rò rỉ. | Mức 1 *(Tối thiểu)* | **24,0** | Lệch chuẩn hóa hoặc quên khóa seed → kiểm tra `worker_init_fn` và lưu hash commit tự động. |
| **Tuần 4** | `14/12 – 20/12/2026` | Tác vụ A — `ConvNeXt`, `Swin` & XAI (**M2**) | Huấn luyện `ConvNeXt-Tiny` & `Swin-Tiny` (`224×224`) trên Figshare. Sinh bản đồ `Grad-CAM++` cho ca đúng/sai. *[Mức 3 tùy chọn nếu dư giờ: train `DINOv2 ViT-S/14` & `BiomedCLIP ViT-B/16 + LoRA`]*. Kiểm tra **Cổng Go/No-Go 1**. | Đủ tối thiểu 3 họ mô hình (Mức 2) cho Tác vụ A + bộ ảnh XAI; Báo cáo **M2**. | Mức 2 *(Đủ tốt)* | **25,0** | `Swin-Tiny` hội tụ chậm → bật `Warmup 5 epoch`; tránh quá tải bằng cách đẩy Mức 3 sang Tuần 7 nếu thiếu giờ. |
| **Tuần 5a** | `21/12 – 24/12/2026` | Tác vụ B — `ResNet-50 + U-Net` | Huấn luyện độc lập lần 2 trên cùng encoder: `ResNet-50 + U-Net` (`224×224`) với `BCE + Soft Dice Loss` (ép `FP32`). Quét ngưỡng $\tau$ trên `val`; đo `Tumor Dice, Mean IoU, HD95` (+ `All-Slices Dice, FMR` nếu có lát rỗng). Viết Chương 3 (Phần 1). | Checkpoint `ResNet-50 + U-Net`; bảng chỉ số phân đoạn baseline. | Mức 1 *(Tối thiểu)* | **14,0** | Underflow `Dice Loss` ở FP16 → bắt buộc tắt `autocast` khi tính hàm loss (`float32`). |
| **Tuần 5b** | `25/12 – 27/12/2026` | Tác vụ B — `ConvNeXt + UPerNet` & Ôn thi | Chạy huấn luyện nền qua đêm `ConvNeXt-Tiny + UPerNet` (`224×224`, `BS = 8 × 4` + `Gradient Checkpointing`). Ban ngày ưu tiên ôn thi cuối kỳ 2 môn đầu (`28/12` & `29/12`). | Checkpoint `ConvNeXt-Tiny + UPerNet`; hoàn tất chuẩn bị thi 2 môn đầu. | Mức 2 *(Đủ tốt)* | **10,0** | Trùng cao điểm ôn thi → tận dụng tối đa lịch chạy script tự động qua đêm. |
| **Tuần 6** | `28/12/2026 – 03/01/2027` | Tác vụ B — `Swin + UPerNet` *(Tuần thi)* | Dự thi *Kiến trúc máy tính* (`28/12`) & *Kiểm thử phần mềm* (`29/12`). Từ chiều `29/12` huấn luyện `Swin-Tiny + UPerNet` (`224×224`, `BS = 8 × 4` + `GC`). Kiểm tra **Cổng Go/No-Go 2**. | Hoàn tất tối thiểu 3 encoder phân đoạn (Mức 2); bộ ảnh overlay `Ground Truth vs. Prediction`. | Mức 2 *(Đủ tốt)* | **18,0** | Lịch thi dày → giữ tải nhẹ `18h`, dời hoàn toàn `DINOv2/BiomedCLIP + DPT` sang Mức 3 ở Tuần 7. |
| **Tuần 7** | `04/01 – 10/01/2027` | **Buffer 1** + Kiểm định thống kê + Mức 3 tùy chọn (**M3**) | Dự thi *Pháp luật & ĐĐNN* (`06/01`). Huấn luyện lại model lỗi (nếu có). Chạy kiểm định thống kê (`McNemar` / `Wilcoxon`) cho Tác vụ A & B; phân tích định tính 3–5 ca lỗi khó. *[Mức 3 nếu kịp: `DINOv2/BiomedCLIP + DPT` & đánh giá ngoại suy OOD `LGG-FLAIR` / `BraTS`]*. Chốt 2 model tốt nhất (`Cls` & `Seg`). Viết Chương 3 (Phần 2). | Bảng kiểm định thống kê A & B; phân tích lỗi; chốt cặp model tốt nhất; Báo cáo **M3**. | Mức 3 *(Nâng cao / Đệm)* | **22,0** | Nếu cuối Tuần 6 kích hoạt No-Go 2 → dùng trọn Tuần 7 hoàn thiện sâu cặp `ResNet-50` ở Mức 1. |
| **Tuần 8** | `11/01 – 17/01/2027` | Tác vụ C (CBIR) — Phương án A & Zero-shot | Tái sử dụng các encoder phân lớp đã huấn luyện (tối thiểu 3 họ Mức 2) + 2 mốc đối chứng `Zero-shot` (`DINOv2 ViT-S/14` 384-dim & `BiomedCLIP ViT-B/16` 512-dim). Chuẩn hóa $L_2$ → lập chỉ mục `FAISS IndexFlatIP` (`Gallery = Train`, `Query = Test`). | Bộ mã nguồn CBIR & FAISS; bảng `P@1, P@5, P@10, mAP, Macro-mAP, ms/ảnh` cho Phương án A & Zero-shot. | Mức 1 *(Tối thiểu)* | **24,0** | Nguy cơ lọt bệnh nhân giữa Query và Gallery → chèn `assert` kiểm tra tách biệt `PID` tự động. |
| **Tuần 9** | `18/01 – 24/01/2027` | Tác vụ C (CBIR) — Phương án B (ROI) vs. A & Kiểm định (**M4**) | Dùng **mask dự đoán** của model phân đoạn tốt nhất cắt ROI vuông mở rộng `+20%` biên mô (kèm fallback về Phương án A khi mask rỗng / `< 0,1%` ảnh). So sánh toàn diện Phương án A vs. B *(+ Phương án C Hybrid nếu kịp)* và chạy kiểm định thống kê CBIR. Hoàn chỉnh Chương 3 (Phần 3). | Bảng đối sánh A vs. B (+ C); tệp `.faiss` & metadata đóng gói; Báo cáo **M4**. | Mức 1 *(Tối thiểu)* | **24,0** | Lệch tỷ lệ (*scale shift*) khi crop sát u → khắc phục bằng đệm mô quanh u `+20%` (khảo sát `0/15/25%`). |
| **Tuần 10** | `25/01 – 31/01/2027` | Ứng dụng Web — Backend `FastAPI` | Xây dựng REST API `/predict` bằng `FastAPI`, nạp singleton model chạy `PyTorch FP16` trong `torch.inference_mode()` *(tùy chọn xuất `ONNX FP16` kiểm định sai số `< 1e-3`)*. Tích hợp phân lớp + `Grad-CAM++`, phân đoạn + `No-Tumor Gate`, và truy xuất `FAISS` A/B/C. | Dịch vụ `FastAPI` + tài liệu Swagger; bảng đo độ trễ suy luận (`ms/ảnh`) & VRAM thực tế trên RTX 3050. | Mức 1 *(Tối thiểu)* | **25,0** | Tràn VRAM khi gửi request liên tiếp → dùng singleton pattern + giải phóng cache định kỳ. |
| **Tuần 11** | `01/02 – 07/02/2027` | Ứng dụng Web — Giao diện & Chốt **M5** *(Trước Tết)* | Xây dựng giao diện `Streamlit` (hoặc `React`) kết nối `FastAPI`: tải ảnh, hiển thị xác suất & cảnh báo `< 0,70`, thanh trượt độ mờ mask, lưới Top-K chuyển đổi A/B, xem chi tiết ca bệnh và dòng khuyến cáo y khoa. Viết Chương 4. **Demo chốt M5 vào Thứ 5 (`04/02/2027`)** trước nghỉ Tết (`06/02`). | Ứng dụng Web chạy mượt cục bộ; kiểm thử ca biên (ảnh hỏng, mờ, không u); nghiệm thu **M5**. | Mức 1 *(Tối thiểu)* | **16,0** | Sát kỳ nghỉ Tết Nguyên Đán (`06/02/2027`) → bắt buộc đóng gói demo gọn trước ngày `05/02`. |
| **Tuần 12** | `08/02 – 14/02/2027` | **Buffer 2 THẬT** *(Nghỉ Tết & Dự phòng 100%)* | Nghỉ Tết Nguyên Đán; chỉ dành quỹ giờ dự phòng nhẹ để xử lý dứt điểm các lỗi/tồn đọng còn sót từ Tuần 1–11. **Tuyệt đối không mở thêm thí nghiệm hay mô hình mới.** | Đóng băng 100% bảng số liệu thực nghiệm, biểu đồ và bản dựng hệ thống demo. | Mức 1 *(Tối thiểu)* | **12,0** | Mất nhịp làm việc sau kỳ nghỉ → giữ khối lượng nhẹ `12h`, bảo toàn năng lượng cho chặng nước rút. |
| **Tuần 13** | `15/02 – 21/02/2027` | Hoàn thiện Toàn văn Báo cáo Khóa luận | Ghép nối Chương 1–5 đã viết cuốn chiếu; viết Chương 5 (Kết luận, Giới hạn & Hướng phát triển) và phần Thảo luận sâu; rà soát đối chiếu chéo từng con số giữa văn bản, bảng biểu, đồ thị và log CSV/JSON. Gửi GVHD duyệt bản thảo hoàn chỉnh. | Bản thảo toàn văn báo cáo khóa luận hoàn chỉnh, nhất quán số liệu 100%. | Mức 1 *(Tối thiểu)* | **26,0** | Lệch số liệu giữa văn bản và bảng kết quả → đối chiếu trực tiếp với tệp log gốc của từng lượt chạy. |
| **Tuần 14** | `22/02 – 28/02/2027` | Đóng gói Mã nguồn, Slide & Diễn tập Bảo vệ | Dọn sạch kho mã nguồn tái lập (`README.md`, `requirements.txt`, `configs/`, hướng dẫn chạy lại). Quay video demo dự phòng. Thiết kế slide thuyết trình (15–20 phút) và luyện tập bộ câu hỏi phản biện chuyên sâu. | Quyển khóa luận bản in cuối, Slide bảo vệ, Repo Git đóng gói & Video demo dự phòng. | Mức 1 *(Tối thiểu)* | **24,0** | Mốc nộp `28/02/2027` là giả định chuẩn 14 tuần → cập nhật linh hoạt ngay khi Khoa ra thông báo chính thức. |
| **TỔNG** | **14 Tuần (15 mục)** | — | — | **Hoàn thành trọn vẹn Khóa luận Tốt nghiệp** | **3 Mức** | **326,0** | — |

### 2.2. Kế hoạch thích ứng Lịch thi học kỳ & Giả định vận hành
- **Lịch thi học kỳ dự kiến (cần đối chiếu lại thông báo chính thức của Phòng Đào tạo):**
  1. **`28/12/2026` (07:30 – 09:30) — *Kiến trúc máy tính* (Tuần 6):** Tập trung ôn từ `25–27/12` (Tuần 5b), đẩy tiến trình train `ConvNeXt-Tiny + UPerNet` chạy tự động qua đêm.
  2. **`29/12/2026` (09:30 – 11:30) — *Kiểm thử phần mềm* (Tuần 6):** Chỉ bắt đầu train `Swin-Tiny + UPerNet` từ chiều tối `29/12`, giới hạn tổng giờ Tuần 6 ở mức `18h`.
  3. **`06/01/2027` (09:30 – 11:30) — *Pháp luật & đạo đức nghề nghiệp* (Tuần 7):** Ôn tập ngày `04–05/01`; dành trọn giai đoạn `07–10/01` để chạy kiểm định thống kê, phân tích lỗi và hoàn thành mốc `M3`.
- **Quản trị quỹ giờ cá nhân:** Định mức `326h` (~`23,3h/tuần`) đã khấu trừ lịch giảng dạy thêm JavaScript và việc cá nhân; nếu lịch bận đột xuất làm hụt giờ dưới ngưỡng cho phép ở Tuần 4, kích hoạt ngay **Cổng Go/No-Go 1**.

---

## 3. Hệ thống 5 Mốc Kiểm duyệt với GVHD (`M1 – M5`)

| Mốc | Hạn chót (Deadline) | Thời điểm | Sản phẩm bàn giao trọng tâm cho GVHD | Câu hỏi xin ý kiến & Vấn đề thảo luận với GVHD |
| :---: | :---: | :---: | :--- | :--- |
| **`M1`** | **`06/12/2026`** | Cuối Tuần 2 | • Báo cáo kiểm toán rò rỉ dữ liệu 3 lớp.<br/>• Tệp `master_manifest.csv` đã chia `70/15/15` nghiêm ngặt theo `PID` (kèm kiểm chứng `assert` giao tập rỗng).<br/>• Bản nháp Chương 1 & Chương 2. | Hướng sử dụng `Figshare` làm chuẩn lõi tách `PID` kết hợp tách riêng `BRISC 2025` (4 lớp) và `LGG-FLAIR` (đánh giá ngoại suy OOD) đã đủ chặt chẽ về mặt phương pháp luận chưa? |
| **`M2`** | **`20/12/2026`** | Cuối Tuần 4 | • Bảng kết quả Tác vụ A (Phân lớp): tối thiểu 3 họ Mức 2 (`ResNet-50`, `ConvNeXt-Tiny`, `Swin-Tiny`), đủ 5 họ nếu kịp Mức 3.<br/>• Kết quả thí nghiệm đối chứng chia ngẫu nhiên vs. chia theo `PID` trên `ResNet-50`.<br/>• Bộ ảnh trực quan hóa `Grad-CAM++`. | Thiết lập và số liệu đối chứng hiệu ứng rò rỉ bệnh nhân trên `ResNet-50` đã đủ sức thuyết phục để đưa vào chương Thực nghiệm làm luận điểm bảo vệ chính chưa? |
| **`M3`** | **`10/01/2027`** | Cuối Tuần 7 | • Bảng kết quả Tác vụ B (Phân đoạn): tối thiểu 3 encoder Mức 2 (`U-Net`, `UPerNet`), kèm Mức 3 (`DPT`, ngoại suy OOD) nếu kịp.<br/>• Kết quả kiểm định thống kê (`McNemar` / `Wilcoxon`) cho Tác vụ A & B + phân tích định tính 3–5 ca lỗi.<br/>• Chốt 2 mô hình tốt nhất (`Cls` & `Seg`). | Để sinh mask phục vụ nhánh ROI của bài toán CBIR và tích hợp Web App thời gian thực, nên ưu tiên mô hình đạt `Tumor-Only Dice` cao nhất tuyệt đối hay mô hình cân bằng tốt hơn với độ trễ suy luận thấp? |
| **`M4`** | **`24/01/2027`** | Cuối Tuần 9 | • Bảng đối sánh toàn diện CBIR **Phương án A vs. Phương án B** (+ Phương án C nếu có) kèm 2 mốc `Zero-shot` trên `FAISS IndexFlatIP`.<br/>• Kiểm định thống kê CBIR, phân rã độ trễ `ms/ảnh`, đóng gói tệp `.faiss` & metadata.<br/>• Bản thảo hoàn chỉnh Chương 3. | Cơ chế mở rộng khung bao vùng u `+20%` biên mô (*augmented ROI*) kết hợp quy tắc tự động `fallback` về Phương án A khi mask dự đoán rỗng / diện tích `< 0,1%` đã hợp lý và công bằng chưa? |
| **`M5`** | **`04/02/2027`** | Thứ 5 Tuần 11<br/>*(Trước Tết 06/02)* | • Trình diễn trực tiếp **Web App** (`FastAPI` + `Streamlit`/`React`) vận hành mượt trên máy cá nhân RTX 3050.<br/>• Bản thảo Chương 4 & dàn ý chi tiết hoàn thiện toàn văn khóa luận. | Luồng trải nghiệm người dùng, cách hiển thị mask/Grad-CAM++/Top-K và cảnh báo y khoa đã đáp ứng yêu cầu hội đồng chưa? Cần nhấn mạnh thêm khía cạnh nào ở phần Thảo luận? |

---

## 4. Lộ trình Biên soạn Báo cáo Cuốn chiếu & Ma trận Thực nghiệm

### 4.1. Kế hoạch viết báo cáo cuốn chiếu (Chương 1 đến Chương 5)
Thay vì dồn toàn bộ việc viết luận văn vào 2 tuần cuối, báo cáo được biên soạn cuốn chiếu ngay khi đóng băng từng giai đoạn thực nghiệm:

| Tuần chốt | Giai đoạn thời gian | Hạng mục chương mục | Nội dung hoàn thành và dữ liệu đính kèm |
| :---: | :---: | :--- | :--- |
| **Tuần 2** | `30/11 – 06/12/2026` | **Chương 1 & Chương 2** | Chương 1 (*Đặt vấn đề, Mục tiêu & Phạm vi*) + Chương 2 (*Khảo sát phả hệ dữ liệu Figshare/BRISC/LGG-FLAIR, Bằng chứng rò rỉ & Quy trình làm sạch 3 lớp*); kèm biểu đồ phân bố dữ liệu. |
| **Tuần 5** | `21/12 – 27/12/2026` | **Chương 3 (Phần 1)** | Cơ sở lý thuyết kiến trúc mô hình, tối ưu hóa VRAM & phương pháp Phân lớp/Phân đoạn; điền bảng kết quả Tác vụ A (`Acc, Macro-F1, ECE, CM`) và thí nghiệm đối chứng rò rỉ. |
| **Tuần 7** | `04/01 – 10/01/2027` | **Chương 3 (Phần 2)** | Điền bảng kết quả Tác vụ B (`Tumor Dice, IoU, HD95, All-Slices Dice, FMR`), kết quả kiểm định ý nghĩa thống kê A & B, bộ ảnh `Grad-CAM++` / overlay `GT vs. Pred` và phân tích 3–5 ca lỗi khó. |
| **Tuần 9** | `18/01 – 24/01/2027` | **Chương 3 (Phần 3)** | Hoàn thiện toàn bộ Chương 3: cơ sở trích xuất đặc trưng chuẩn hóa $L_2$, `FAISS IndexFlatIP`, bảng đối sánh Phương án A vs. B (+ Zero-shot & Hybrid C), phân rã độ trễ truy vấn `ms/ảnh`. |
| **Tuần 11** | `01/02 – 07/02/2027` | **Chương 4** | Thiết kế & Triển khai Hệ thống Web: sơ đồ kiến trúc tách tầng `FastAPI` – UI, cơ chế `No-Tumor Gate`, ảnh chụp giao diện thực tế và benchmark tài nguyên suy luận trên RTX 3050. |
| **Tuần 13** | `15/02 – 21/02/2027` | **Chương 5 & Toàn văn** | Chương 5 (*Kết luận, Giới hạn đề tài & Hướng phát triển 3D/DICOM*); hoàn thiện Thảo luận tổng hợp và kiểm tra đối chiếu chéo 100% số liệu với tệp log gốc. |
| **Tuần 14** | `22/02 – 28/02/2027` | **Đóng gói & Bảo vệ** | Xuất bản in cuối cùng, hoàn thiện Slide thuyết trình 15–20 phút, quay video demo dự phòng và niêm phong kho mã nguồn Git tái lập. |

### 4.2. Tóm tắt Ma trận Thực nghiệm chuẩn bị sẵn cho Báo cáo
- **Bảng A — Thực nghiệm Tác vụ A (Phân lớp `224×224`, tối đa 6 cấu hình):**
  - *Mức 1 (2 dòng):* `ResNet-50 (5-fold PID)` + `ResNet-50 (Random split đối chứng rò rỉ)`.
  - *Mức 2 (+2 dòng):* `ConvNeXt-Tiny (Full FT)` + `Swin-Tiny (Full FT, Warmup 5 epochs)`.
  - *Mức 3 (+2 dòng):* `DINOv2 ViT-S/14 (Partial FT 3 khối cuối / LoRA + GC)` + `BiomedCLIP ViT-B/16 (LoRA r=8 + GC)`.
- **Bảng B — Thực nghiệm Tác vụ B (Phân đoạn `224×224`, tối đa 7 cấu hình):**
  - *Mức 1 (1 dòng):* `ResNet-50 + U-Net` trên Figshare.
  - *Mức 2 (+2 dòng):* `ConvNeXt-Tiny + UPerNet` + `Swin-Tiny + UPerNet`.
  - *Mức 3 (+4 dòng):* `DINOv2 ViT-S/14 + DPT` + `BiomedCLIP ViT-B/16 + DPT` + 2 dòng đánh giá ngoại suy Zero-shot OOD của mô hình tốt nhất trên `LGG-FLAIR` và `BraTS 2023`.
- **Bảng C — Thực nghiệm Tác vụ C (CBIR `FAISS IndexFlatIP`, tối đa 19 cấu hình):**
  - *Mức 1 (2 dòng):* `ResNet-50 Fine-tuned` × `{Phương án A, Phương án B (+20% ROI)}`.
  - *Mức 2 (+8 dòng):* `ConvNeXt-Tiny` × `{A, B}`, `Swin-Tiny` × `{A, B}`, cùng 2 mốc đối chứng `Zero-shot` (`DINOv2 ViT-S/14` 384-dim × `{A, B}` và `BiomedCLIP ViT-B/16` 512-dim × `{A, B}`).
  - *Mức 3 (+9 dòng):* Fine-tuned `DINOv2` × `{A, B}` + Fine-tuned `BiomedCLIP` × `{A, B}` + `Phương án C (Hybrid Fusion)` cho các encoder.

### 4.3. Ba luận điểm phản biện trọng tâm cần chuẩn bị trước Hội đồng
1. **Giải thích độ chính xác thực chất (~93%–96%) so với con số ảo (~99%) trên Kaggle:** Chủ động trình bày bằng chứng kiểm toán rò rỉ bệnh nhân (95,5%–100%) cùng kết quả đối chứng trực tiếp trên `ResNet-50` để khẳng định tính liêm chính khoa học và khả năng tổng quát hóa sang bệnh nhân mới.
2. **Đánh giá khách quan CNN hiện đại (`ConvNeXt-Tiny`) vs. Foundation Models (`DINOv2`, `BiomedCLIP`):** Không mặc định Foundation Models luôn vượt trội ở mọi tác vụ nội miền; chỉ rõ CNN hiện đại thường cạnh tranh rất sát ở Phân lớp nội miền, trong khi Foundation Models phát huy ưu thế rõ rệt ở chất lượng biểu diễn truy xuất CBIR (kể cả `Zero-shot`) và độ bền ngoại suy khác chuỗi xung (Nhánh 3).
3. **Minh bạch hóa sai số lan truyền ở Phương án B (ROI CBIR):** Phân tích thẳng thắn các ca khối u kích thước rất nhỏ hoặc ranh giới mờ bị phân đoạn thiếu dẫn tới Phương án B suy giảm so với Phương án A — từ đó làm nổi bật vai trò của biên mở rộng `+20%`, cơ chế `fallback` về A và sự bù trừ của Phương án C (`Hybrid Fusion`).

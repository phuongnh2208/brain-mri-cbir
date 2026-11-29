# Hồ sơ Đề tài: Mục tiêu, 3 Tác vụ, 5 Họ Mô hình & Ngân sách VRAM

> **Tên đề tài (Hồ sơ đăng ký):** *Nghiên cứu và xây dựng hệ thống truy xuất ảnh MRI não tương tự dựa trên đặc trưng toàn ảnh và vùng khối u*  
> **Định hướng triển khai nâng cấp (2023–2026):** *Thiết kế Hệ thống Phân lớp, Phân đoạn và Truy xuất Ảnh MRI U não (CBIR) bằng Deep Learning và Foundation Models trên GPU NVIDIA RTX 3050 6GB*  
> **Vai trò tài liệu:** Tệp nguồn số 2 (`01_ho_so_de_tai.md`) — chuẩn hóa mục tiêu học thuật, đặc tả kỹ thuật 3 tác vụ, kiến trúc 5 họ mô hình và ngân sách bộ nhớ phần cứng.

---

## 1. Tổng quan Đề tài, Mục tiêu và Phạm vi Nghiên cứu

### 1.1. Bối cảnh và Ba nút thắt trọng tâm
Khóa luận hướng tới xây dựng một hệ thống hỗ trợ tra cứu ca bệnh ảnh cộng hưởng từ (MRI) u não hoàn chỉnh, kết hợp chặt chẽ giữa tính cập nhật học thuật giai đoạn 2023–2026 và tính khả thi thực nghiệm trên phần cứng phổ thông (**GPU NVIDIA RTX 3050 Laptop 6 GB VRAM**). Thiết kế tổng thể giải quyết đồng bộ ba nút thắt kỹ thuật cốt lõi:

1. **Chống rò rỉ dữ liệu cấp độ bệnh nhân (Patient-level Leakage Prevention):** Loại bỏ tình trạng chồng lấn bệnh nhân (95,5%–100% ở các tập chia mặc định trên Kaggle) và nhiễu nguồn–nhãn thông qua hệ quy chiếu dữ liệu 3 nhánh và quy trình lọc trùng 3 lớp.
2. **Kiến trúc song nhiệm tối ưu bộ nhớ tại điểm hội tụ `224×224`:** Tuyển chọn 5 họ mô hình đại diện cho sự tiến hóa từ CNN cổ điển đến Foundation Models y sinh, huấn luyện độc lập 2 lần trên cùng bộ mã hóa (encoder) cho Phân lớp và Phân đoạn trong ngưỡng an toàn **1,16–2,15 GB VRAM**.
3. **Giao thức đối sánh CBIR không sai lệch:** So sánh công bằng giữa đặc trưng toàn ảnh (**Phương án A**), đặc trưng vùng u cắt từ **mask dự đoán** có mở rộng biên mô (**Phương án B**) và hợp nhất đa góc nhìn (**Phương án C**) trên chỉ mục chính xác `FAISS IndexFlatIP`.

### 1.2. Đóng góp thực hiện và Giới hạn phạm vi
Theo hồ sơ đề tài gốc và thiết kế mở rộng, nội dung thực hiện gồm 4 trụ cột:
- **Tái lập có kiểm chứng:** Triển khai quy trình tiền xử lý, chia tách dữ liệu theo mã bệnh nhân (`PID`), khóa hạt giống ngẫu nhiên (`seed`), lưu cấu hình YAML và công bố đầy đủ bộ chỉ số thực đo. *Lưu ý đối chiếu:* Hồ sơ đề tài cơ sở đặt mức nền là `ResNet-18` và `U-Net`; thiết kế thực thi nâng chuẩn baseline lên **`ResNet-50` + `U-Net`** và mở rộng sang 5 họ kiến trúc hiện đại.
- **Thực nghiệm đối sánh hệ thống:** Đánh giá xuyên suốt các họ mô hình trên cùng tập kiểm thử, đối chứng hiệu ứng rò rỉ dữ liệu, đối chứng `Zero-shot` vs. `Fine-tuned` và so sánh truy xuất toàn ảnh với vùng khối u (ROI).
- **Tích hợp ứng dụng Web hoàn chỉnh:** Xây dựng hệ thống tách tầng Backend (`FastAPI`) và Frontend (`Streamlit` hoặc `React`), hỗ trợ tải ảnh MRI, hiển thị nhãn dự đoán kèm bản đồ giải thích XAI, chồng lớp mask vùng u (tích hợp cổng lọc `No-Tumor Gate`) và tra cứu `Top-K` ca bệnh tương tự.
- **Phân tích sai số và chi phí suy luận:** Báo cáo kiểm định thống kê, phân tích định tính các ca dự đoán/truy xuất sai điển hình, phân rã độ trễ suy luận (`ms/ảnh`) và mức tiêu thụ VRAM thực tế.

> [!IMPORTANT]
> **Giới hạn học thuật và khuyến cáo y khoa:** Độ liên quan trong đánh giá truy xuất được xác định theo **nhãn loại khối u**, chưa đại diện cho mức tương đồng lâm sàng toàn diện hay phác đồ điều trị. Mọi giao diện và phản hồi API bắt buộc gắn thông báo: *"Hệ thống chỉ phục vụ mục đích học tập và nghiên cứu thực nghiệm, không dùng để chẩn đoán hoặc điều trị y khoa."*

---

## 2. Đặc tả Kỹ thuật 3 Tác vụ Nghiên cứu

```mermaid
flowchart LR
    IMG["Ảnh MRI đầu vào<br/>(Chuẩn hóa 224×224)"] --> CLS["Tác vụ A: Phân lớp<br/>(5 Họ Encoder + Head)"]
    IMG --> SEG["Tác vụ B: Phân đoạn<br/>(Encoder + U-Net/UPerNet/DPT)"]
    CLS -->|"Tái dụng Encoder<br/>(Bỏ Classifier)"| PA["Phương án A:<br/>Embedding Toàn ảnh"]
    SEG -->|"Mask dự đoán<br/>(+ No-Tumor Gate)"| ROI["Cắt khung bao ROI<br/>(+20% biên mô / Fallback A)"]
    ROI --> PB["Phương án B:<br/>Embedding Vùng u (ROI)"]
    PA --> FAISS["Tác vụ C: CBIR<br/>L2-Norm + FAISS IndexFlatIP"]
    PB --> FAISS
    FAISS --> TOPK["Top-K Ca MRI Tương tự<br/>(+ Phương án C Hybrid)"]
```

### 2.1. Tác vụ A — Phân lớp loại khối u (Classification — Bài toán hỗ trợ & Nguồn Encoder CBIR)
- **Thiết lập bài toán:**
  - *Chuẩn lõi 3 lớp u:* `glioma`, `meningioma`, `pituitary` trên Nhánh 1 (`Figshare`, 233 bệnh nhân, khuyến nghị 5-fold CV theo `PID` hoặc chia cố định `70/15/15`).
  - *Chuẩn mở rộng 4 lớp:* Bổ sung lớp `no_tumor` trên Nhánh 2 (`BRISC 2025`, chạy 3–5 `seed` cố định).
- **Tiền xử lý & Tăng cường dữ liệu (Albumentations):**
  - Ảnh mức xám sau cắt bỏ viền đen thừa được nhân 3 kênh, đưa về `224×224`, chuẩn hóa `mean/std` theo đúng trọng số gốc (`ImageNet` cho ResNet/ConvNeXt/Swin/DINOv2; thống kê `OpenCLIP` cho BiomedCLIP).
  - Chỉ tăng cường trên `train`: lật ngang (`p = 0.5`), xoay nhẹ (`±15°`), dịch chuyển/co giãn nhẹ (`±5%`), biến thiên sáng/tương phản vừa phải, nhiễu Gaussian nhẹ.
  - **Quy tắc giải phẫu bắt buộc:** Tuyệt đối **cấm lật dọc (`VerticalFlip`)** vì u tuyến yên (*pituitary*) nằm cố định tại vùng hố yên nền sọ trên mặt phẳng Coronal/Sagittal.
- **Tối ưu hóa & Huấn luyện:**
  - Hàm mất mát: `CrossEntropyLoss` có `label_smoothing = 0.05–0.1` kết hợp trọng số lớp nghịch đảo tần suất (xử lý lệch lớp trên Figshare: 708 Meningioma vs. 1.426 Glioma).
  - Bộ tối ưu: `AdamW` (`weight_decay = 1e-2`), lịch học `CosineAnnealingLR` kèm `Warmup` tuyến tính 5 epoch; tốc độ học `1e-4 – 3e-4` cho CNN/Swin/Head/LoRA và `1e-5 – 3e-5` cho các khối cuối mở khóa của ViT.
  - Huấn luyện tối đa 40–50 epoch, `Early Stopping` (`patience = 8–10`) và chọn checkpoint tốt nhất dựa trên **`Macro-F1` của tập `val`**.
- **Chỉ số đánh giá & Khả năng giải thích (XAI):**
  - Chỉ số định lượng: `Accuracy`, `Macro-Precision`, `Macro-Recall`, `Macro-F1`, `Per-class F1`, `Macro ROC-AUC`, `Confusion Matrix` và **Expected Calibration Error (`ECE`)** để đo mức độ quá tự tin.
  - Trực quan hóa XAI: **`Grad-CAM++`** cho nhóm CNN/Swin và **`Attention Rollout` / `Patch-Norm Map`** cho nhóm ViT (DINOv2, BiomedCLIP) trên cả ca dự đoán đúng và sai.

### 2.2. Tác vụ B — Phân đoạn vùng khối u (Segmentation — Bài toán hỗ trợ tạo ROI)
- **Cơ chế huấn luyện độc lập lần 2:** Giữ nguyên kiến trúc encoder của từng họ mô hình (khởi tạo từ trọng số pretrained gốc; có thể chạy thêm thí nghiệm phụ khởi tạo từ encoder Tác vụ A để kiểm chứng chuyển giao đặc trưng) và thay đầu phân loại bằng bộ giải mã mật độ cao (`U-Net`, `UPerNet`, hoặc `DPT`).
- **Hàm mất mát tổ hợp (Ép tính toán ở `FP32`):** Kết hợp `BCEWithLogitsLoss` (giám sát từng điểm ảnh) và **Batch-level Soft Dice Loss** (ổn định gradient khi có khối u nhỏ hoặc lát cắt rỗng). Phép tính loss bắt buộc đặt ngoài ngữ cảnh `autocast` (`logits.float()`, `mask.float()`, kèm hằng số làm trơn $\epsilon$):
  $$\mathcal{L}_{\text{seg}} = \mathcal{L}_{\text{BCE}}(p, g) + \left(1 - \frac{2 \sum_i p_i g_i + \epsilon}{\sum_i p_i + \sum_i g_i + \epsilon}\right)$$
- **Xử lý cạm bẫy mặt nạ rỗng (*Empty-Mask Pitfall*) & Bộ chỉ số chuẩn:**
  - Ngưỡng nhị phân hóa $\tau$ được quét tối ưu trên tập `val` trong dải `[0.35, 0.65]` (mặc định `0.5`).
  - **`Tumor-Only Mean Dice (DSC)` & `Mean IoU`:** Chỉ tính trên các lát cắt thực sự có khối u (100% tập test Figshare; 860 lát có u của BRISC 2025).
  - **`HD95` (95th Percentile Hausdorff Distance, đơn vị pixel):** Đánh giá sai số hình học đường biên khối u ở phân vị 95% trên các lát cắt có u.
  - **`All-Slices Dice` & `False Mask Rate (FMR)`:** Chỉ báo cáo cho các bộ dữ liệu có lát cắt bình thường/không u (`BRISC 2025`, `LGG-FLAIR`), trong đó `FMR` đo tỷ lệ phần trăm lát cắt không u bị sinh vùng dương tính giả; đối với `Figshare` ghi rõ `N/A`.

### 2.3. Tác vụ C — Truy xuất ảnh MRI tương tự (CBIR — Bài toán trọng tâm)
- **Trích xuất đặc trưng & Chỉ mục tìm kiếm:**
  - Tái sử dụng trực tiếp encoder từ Tác vụ A (loại bỏ lớp phân loại tuyến tính cuối), kết hợp `GAP`/`GeM` (CNN/Swin) hoặc `[CLS]` token (ViT), kèm 2 mốc đối chứng **`Zero-shot`** (`DINOv2` và `BiomedCLIP` chưa tinh chỉnh).
  - Mọi vector đặc trưng $f \in \mathbb{R}^d$ ($d \in \{384, 512, 768, 2048\}$) được chuẩn hóa chuẩn $L_2$: $\hat{f} = f / \|f\|_2$. Khi $\|\hat{f}\|_2 = 1$, tích vô hướng trùng khớp tuyệt đối với **Cosine Similarity**.
  - Sử dụng chỉ mục tìm kiếm chính xác 100% **`FAISS IndexFlatIP`** trên CPU (chỉ tốn **14,65 MB RAM** cho 5.000 vector 768 chiều, **29,30 MB** cho 10.000 vector 768 chiều và **78,12 MB** cho 10.000 vector 2.048 chiều — không bị nhiễu bởi sai số xấp xỉ như HNSW).
- **Giao thức tách biệt Gallery / Query:**
  - Đánh giá thực nghiệm: **`Gallery = Train`**, **`Query = Test`** (tách biệt tuyệt đối mã bệnh nhân `PID`).
  - Đóng gói ứng dụng Web thực tế: **`Gallery = Train + Val`**.
- **Bốn cấu hình đối sánh truy xuất:**

| Phương án CBIR | Cơ chế trích xuất đặc trưng | Ưu điểm kỹ thuật & lâm sàng | Rủi ro & Cơ chế kiểm soát bắt buộc |
| :--- | :--- | :--- | :--- |
| **Phương án A**<br/>*Toàn ảnh (Whole-Image)* | Đưa lát cắt MRI `224×224` qua encoder Tác vụ A → chuẩn hóa $L_2$ → `IndexFlatIP`. | Giữ trọn **ngữ cảnh vị trí giải phẫu** (hố yên của Pituitary, màng cứng của Meningioma); nhanh nhất (1 lượt suy luận); không chịu sai số phân đoạn. | Dễ bị nhiễu bởi hình dáng hộp sọ, góc cắt và diện tích nhu mô lành khi khối u nhỏ. |
| **Phương án B1**<br/>*Cắt ROI mở rộng (Core ROI)* | Dùng **mask dự đoán** của mô hình phân đoạn tốt nhất → lấy khung bao vuông mở rộng **`+20%` biên mô quanh u** (khảo sát `0%`, `15%`, `25%`) → resize `224×224` → qua encoder. *(Có thể đối chiếu thêm B1b fine-tune nhẹ trên ảnh ROI).* | Tập trung vào kết cấu nội tại, độ không đồng nhất và viền xâm lấn quanh u (*augmented tumor region*); khử nhiễu nền hộp sọ. | **Tuyệt đối cấm dùng mask chuẩn (GT) của tập `test`**. Bắt buộc có **Fallback về Phương án A** khi mask rỗng, diện tích `< 0,1%` diện tích ảnh, hoặc dự đoán `No Tumor`. |
| **Phương án B2**<br/>*Masked Feature Pooling (Phụ)* | Chạy toàn ảnh 1 lần lấy bản đồ đặc trưng sâu $F \in \mathbb{R}^{C \times H' \times W'}$, nội suy mask dự đoán về $(H', W')$ rồi lấy trung bình có trọng số trong vùng mask. | Không gây lệch tỷ lệ không gian (*scale shift*), không cần chạy encoder lần 2. | Độ phân giải bản đồ cuối thấp (`7×7` hoặc `14×14`/`16×16`), dễ làm thô hóa u rất nhỏ. |
| **Phương án C**<br/>*Hợp nhất (Hybrid Fusion)* | Kết hợp tuyến tính điểm tương đồng: $S = \alpha S_A + (1 - \alpha) S_B$, tối ưu trọng số $\alpha \in [0.3, 0.7]$ trên tập `val` (chạy cho encoder tốt nhất hoặc nhóm mở rộng). | Dung hòa đồng thời **vị trí giải phẫu toàn cục** (A) và **hình thái tổn thương cục bộ** (B). | Duy trì song song 2 chỉ mục `IndexFlatIP` (chi phí bộ nhớ không đáng kể, chỉ vài chục MB RAM). |

- **Bộ chỉ số đánh giá CBIR:** `Precision@1`, `Precision@5`, `Precision@10`, `mAP` (ghi rõ tính trên toàn bộ danh sách xếp hạng hay giới hạn Top-K), **`Macro-mAP`** (trung bình theo từng lớp u để chống lệch phân bố lớp), và **bảng phân rã thời gian truy vấn thực đo (`ms/ảnh`)** gồm 4 chặng: tiền xử lý → phân đoạn sinh mask → trích xuất embedding → tìm kiếm FAISS.

---

## 3. Năm Họ Kiến trúc Mô hình & Cơ sở Tuyển chọn

### 3.1. Điểm hội tụ độ phân giải `224×224` và Lý do loại trừ các mô hình khác
- **Điểm hội tụ `224×224`:** Kích thước `224` chia hết đồng thời cho **32** ($7 \times 32$, bước nhảy chuẩn của ResNet, ConvNeXt, Swin), cho **16** ($14 \times 16$, kích thước patch của BiomedCLIP ViT-B/16) và cho **14** ($16 \times 14$, kích thước patch của DINOv2 ViT-S/14 & ViT-B/14). Nhờ đó cả 5 họ mô hình so sánh công bằng trên cùng kích thước đầu vào mà không cần nội suy lại vector mã hóa vị trí (*positional embeddings*).
- **Lập luận loại trừ minh bạch trước hội đồng:**
  - *`BrainSegFounder` / `SwinUNETR 3D`:* Thiết kế cho khối thể tích 3D `(96, 96, 96)` (~62M tham số), không tương thích trực tiếp với lát cắt 2D rời rạc của Figshare/BRISC và tốn VRAM tích chập 3D → đại diện 2D tương ứng là **`Swin-Tiny + UPerNet`**.
  - *`MedNeXt`:* Thuần 3D trong hệ sinh thái `nnU-Net`, thiếu trọng số tiền huấn luyện 2D chuẩn hóa cho song nhiệm Phân lớp + Phân đoạn → đại diện hiện đại tương ứng là **`ConvNeXt-Tiny`**.
  - *`MedSAM` / `SAM-2` gốc:* Hoạt động ở `1024×1024` gây bùng nổ bộ nhớ self-attention bậc hai trên GPU 6 GB và phụ thuộc prompt hộp giới hạn thủ công từ người dùng. (Nếu cần đối chứng họ SAM cho phân đoạn, chỉ xét tùy chọn phụ **`SAM-Med2D`** ở `256×256`).
  - *`Swin-UMamba`:* Phụ thuộc thư viện biên dịch CUDA đặc thù (`mamba_ssm`, `causal_conv1d`) tối ưu cho Linux, dễ lỗi môi trường trên Windows.

### 3.2. Bảng tổng hợp 5 Họ Kiến trúc Đề xuất

| STT | Họ kiến trúc & Trường phái | Encoder & Trọng số gốc | Cấu hình Phân lớp & CBIR (Tác vụ A & C) | Cấu hình Phân đoạn (Tác vụ B) | Tham số ước tính (Cls / Seg) | Chiến lược huấn luyện trên RTX 3050 6GB |
| :---: | :--- | :--- | :--- | :--- | :---: | :--- |
| **1** | **`ResNet-50`**<br/>*CNN cổ điển (Baseline)* | `resnet50`<br/>*(ImageNet-1k)* | GAP/GeM + Dropout + Linear<br/>(`dim = 2048`) | `smp.Unet("resnet50")` | 25,6 M / 32,5 M | **Full Fine-Tuning** + AMP FP16 (`BS = 16 × 2`) |
| **2** | **`ConvNeXt-Tiny`**<br/>*CNN hiện đại hóa* | `convnext_tiny`<br/>*(ImageNet-22k / 1k)* | GAP/GeM + LayerNorm + Linear<br/>(`dim = 768`) | `smp.UPerNet("tu-convnext_tiny")` | 28,6 M / ~38,0 M | **Full Fine-Tuning** + AMP FP16 (`BS = 16 × 2` cho Cls; `BS = 8 × 4` + GC cho Seg) |
| **3** | **`Swin-Tiny`**<br/>*Hierarchical ViT* | `swin_tiny_patch4_window7_224`<br/>*(ImageNet)* | Global Pool + LayerNorm + Linear<br/>(`dim = 768`) | `smp.UPerNet("tu-swin_tiny_patch4_window7_224")` | 28,3 M / ~48,0 M | **Full Fine-Tuning** + AMP FP16 + Warmup 5 epoch (`BS = 16 × 2` cho Cls; `BS = 8 × 4` + GC cho Seg) |
| **4** | **`DINOv2`**<br/>*Vision SSL Foundation Model* | **Ưu tiên:** `vit_small_patch14_dinov2` (`LVD-142M`)<br/>*(Biến thể mở rộng: `vit_base_patch14_dinov2`)* | `[CLS]` (+ Mean Patch) → MLP/Linear<br/>(`dim = 384` với S/14; `768` với B/14) | Trích 4 tầng trung gian Transformer + **`DPT` / Multi-layer MLP Decoder** | **S/14:** 22,1 M / 30,5 M<br/>*(B/14: 86,6 M / 102,0 M)* | **S/14:** Partial FT (mở khóa 3 khối cuối) hoặc **LoRA (`r=8, alpha=16`)** + AMP + GC (`BS = 8 × 4`)<br/>*(B/14: Bắt buộc LoRA + GC)* |
| **5** | **`BiomedCLIP`**<br/>*Biomedical VLM Foundation Model* | `BiomedCLIP-PubMedBERT_256-vit_base_patch16_224`<br/>*(PMC-15M, nhánh ảnh ViT-B/16)* | Vision ViT-B/16 (`dim = 768` hoặc `512` sau chiếu `post-proj`) + Linear/MLP | Vision ViT-B/16 trích 4 tầng trung gian + **`DPT` / FPN-UPerNet Decoder** | 86,2 M / ~98,0 M | **Bắt buộc PEFT / LoRA (`r=8, alpha=16, dropout=0.1`)** + AMP + GC (`BS = 8 × 4`) để tiết kiệm VRAM & chống *catastrophic overfitting* |
| *5B* | *`SAM-Med2D` (Tùy chọn đối chứng phụ)* | *SAM-Med2D ViT-B + Medical Adapters (`256×256`, 4,6M ảnh / 19,7M mask)* | *Image Encoder + Pool + Linear* | *Frozen ViT + Medical Adapters + Learnable Prompt + Mask Decoder* | *91,5 M / 95,5 M* | *Đóng băng ViT gốc, chỉ train Adapters + Decoder (~2,5–6,5M tham số) + AMP + GC (`BS = 8`)* |

> [!NOTE]
> **Vì sao chọn `BiomedCLIP` làm họ thứ 5 và bắt buộc dùng LoRA?** `BiomedCLIP` được tiền huấn luyện đối chiếu trên 15 triệu cặp ảnh–chú thích y sinh (`PMC-15M`), tạo không gian ngữ nghĩa vượt trội cho cả Phân lớp và CBIR (so với họ SAM vốn thiên về tách biên cục bộ). Tuy nhiên, thực nghiệm y sinh năm 2025 cảnh báo việc mở khóa *Full Fine-Tuning* toàn bộ 86M tham số của BiomedCLIP dễ gây **quá khớp thảm họa (*catastrophic overfitting*)** và trôi đặc trưng (*representation drift*). Do đó, gắn **LoRA** vào các phép chiếu attention vừa cắt giảm ~65% VRAM huấn luyện vừa giữ ổn định biểu diễn gốc.

---

## 4. Ngân sách Bộ nhớ VRAM & Chiến lược Tối ưu trên RTX 3050 6GB

### 4.1. Phân rã quỹ bộ nhớ và Mô hình hóa VRAM huấn luyện
Trên GPU **NVIDIA RTX 3050 6 GB (`6.144 MB`)**, sau khi khấu trừ phần nền cố định của ngữ cảnh CUDA, cuDNN và hệ điều hành Windows (~`550–750 MB`), **ngưỡng an toàn thực dụng cho PyTorch nằm ở mức `5,2–5,4 GB VRAM`**.

Bảng dưới đây tổng hợp mức tiêu thụ VRAM đỉnh theo mô hình hóa lý thuyết (đã cộng ~`550 MB` CUDA context overhead và trạng thái bậc 1, bậc 2 của `AdamW`) giữa chế độ huấn luyện truyền thống (`Full FP32, BS=16`) và chế độ tối ưu chuẩn khóa luận (`AMP FP16 + Gradient Checkpointing / LoRA, BS=8`):

| Họ mô hình / Cấu hình | Tác vụ A — Phân lớp (`Full FP32, BS=16`) | Tác vụ A — Phân lớp (`AMP + GC/LoRA, BS=8`) | Tác vụ B — Phân đoạn (`Full FP32, BS=16`) | Tác vụ B — Phân đoạn (`AMP + GC/LoRA, BS=8`) | Đánh giá an toàn trên RTX 3050 (6 GB) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`ResNet-50`** (+ `U-Net`) | 2,21 GB | **1,28 GB** | 3,39 GB | **1,68 GB** | Rất an toàn (cho phép chạy `BS = 16 × 2` ở AMP FP16) |
| **`ConvNeXt-Tiny`** (+ `UPerNet`) | 2,60 GB | **1,41 GB** | 3,96 GB | **1,89 GB** | An toàn (`Cls: 16×2`; `Seg: 8×4` + GC) |
| **`Swin-Tiny`** (+ `UPerNet`) | 2,83 GB | **1,46 GB** | 4,61 GB | **2,15 GB** | An toàn (`Cls: 16×2`; `Seg: 8×4` + GC) |
| **`DINOv2 ViT-S/14`** (+ `DPT`) | 1,95 GB | **1,16 GB** | 3,16 GB | **1,58 GB** | Nhẹ nhất trong nhóm ViT; ưu tiên triển khai chính |
| **`DINOv2 ViT-B/14`** (+ `DPT`) | 4,14 GB | **1,40 GB** *(-66%)* | **5,84 GB** *(Nguy cơ OOM)* | **2,03 GB** *(-65%)* | Bắt buộc bật LoRA + GC + AMP nếu chạy biến thể Base |
| **`BiomedCLIP ViT-B/16`** (+ `DPT`) | 3,74 GB | **1,32 GB** *(-65%)* | **5,39 GB** *(Sát trần 5,4 GB)* | **1,87 GB** *(-65%)* | Bắt buộc bật LoRA (`r=8`) + GC + AMP (`BS = 8 × 4`) |
| *`SAM-Med2D ViT-B` (`256×256`)* | *4,12 GB* | *1,41 GB (-66%)* | *5,54 GB (Vượt trần)* | *1,82 GB (-67%)* | *An toàn khi đóng băng ViT, chỉ train Adapters + GC* |

### 4.2. Bốn quy tắc kỹ thuật bắt buộc trong mã nguồn huấn luyện
1. **Automatic Mixed Precision (`AMP FP16`):** Dùng `torch.amp.autocast('cuda', dtype=torch.float16)` kèm `GradScaler('cuda')` giúp giảm 45%–50% bộ nhớ kích hoạt. Luôn gọi `scaler.unscale_(optimizer)` trước `clip_grad_norm_`, và **tính hàm mất mát phân đoạn ở `float32`** ngoài vùng `autocast`.
2. **Gradient Accumulation giữ cố định `Effective Batch Size = 32`:** Đặt `micro_batch` và `accum_steps` trong tệp YAML (`16 × 2 = 32` cho nhóm CNN/Swin phân lớp; `8 × 4 = 32` cho UPerNet/DPT và Foundation Models). Khi gặp tràn bộ nhớ cục bộ, chỉ giảm `micro_batch` và tăng tương ứng `accum_steps`, không làm thay đổi động lực tối ưu.
3. **Gradient Checkpointing (`GC`):** Bật cho `UPerNet`, `DPT`, `DINOv2` và `BiomedCLIP` để giải phóng đồ thị kích hoạt trung gian. Lưu ý cấu hình tương thích gradient đầu vào khi ghép chung `PEFT/LoRA` với checkpointing (đối chiếu qua script thực nghiệm `train/benchmark_vram.py`).
4. **Đo kiểm VRAM thực tế:** Mọi lượt chạy phải ghi tự động `torch.cuda.max_memory_allocated() / 1024**3` (GB), tổng tham số / tham số huấn luyện được và thời gian mỗi epoch vào log CSV/JSON để đối chiếu với bảng lý thuyết.

### 4.3. Ngân sách bộ nhớ và Kiến trúc Tầng Suy luận Web App
- **Tách tầng dịch vụ:** Tách riêng Backend Microservice (`FastAPI`) và Frontend UI (`Streamlit` hoặc `React`) để không giữ mô hình học sâu trong tiến trình giao diện.
- **Chế độ suy luận ổn định & tối ưu:**
  - *Mặc định ổn định:* Nạp 2 mô hình tốt nhất (1 Phân lớp/CBIR + 1 Phân đoạn) dưới dạng **Singleton** khi khởi động server, chạy trong `torch.inference_mode()` với `FP16`, gọi dọn bộ nhớ đệm định kỳ.
  - *Tùy chọn nâng cao:* Hợp nhất trọng số LoRA và xuất sang **`ONNX Runtime FP16`** (`opset=17`, kiểm định sai lệch đầu ra `< 1e-3` và không tụt Dice đường biên; **không dùng INT8** để tránh làm xơ hóa ranh giới khối u). Ngay cả khi nạp đồng thời 2 mô hình cỡ ~90–102M tham số ở FP16 kèm ngữ cảnh CUDA và chỉ mục `FAISS`, tổng mức chiếm dụng chỉ ước tính **`~1,09 GB VRAM`**.
- **Cơ chế an toàn đầu ra trên giao diện:**
  - **`No-Tumor Gate` (cho mô hình 4 lớp nhánh BRISC):** Nếu xác suất dự đoán lớp `No Tumor > 0.85` **VÀ** diện tích vùng mask dự đoán `< 0,15%` diện tích ảnh, hệ thống tự động đặt mask về `0` để triệt tiêu các đốm nhiễu dương tính giả.
  - **Cảnh báo độ không chắc chắn:** Hiển thị cảnh báo rõ ràng trên UI khi xác suất lớp cao nhất `< 0.70`.

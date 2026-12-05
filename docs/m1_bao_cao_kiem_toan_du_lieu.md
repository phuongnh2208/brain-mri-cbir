# Báo cáo Nghiệm thu Mốc M1: Kiểm toán Rò rỉ Dữ liệu 3 Lớp & Đóng băng Tập mẫu

> **Đề tài:** Nghiên cứu và xây dựng hệ thống truy xuất ảnh MRI não tương tự dựa trên đặc trưng toàn ảnh và vùng khối u  
> **Mốc kiểm duyệt:** **M1 — Cuối Tuần 2 (`06/12/2026`)**  
> **Tệp dữ liệu đóng băng:** `data/processed/master_manifest.csv` (`12.993` dòng × `22` cột, `seed = 42`)  
> **Mã băm niêm phong (`SHA-256`):** `202ce6468793a998d39d3a9401cb6ddef7000c5033cadf3e1ecf5457845314f2`  
> **Nhật ký kiểm toán máy đọc:** `outputs/audit/leakage_audit.json`

---

## 1. Tóm tắt Điều hành (Executive Summary)

Toàn bộ `12.993` lát cắt MRI sọ não từ 3 bộ dữ liệu công khai (`Figshare`, `BRISC 2025`, `LGG-FLAIR`) đã được chuẩn hóa sang định dạng **`PNG 8-bit` không nén mất mát** (xóa sạch metadata/bảng lượng tử hóa JPEG để triệt tiêu *Source–Label Confound*) và đi qua **đường ống kiểm toán rò rỉ 3 lớp** trên GPU NVIDIA RTX 3050 6GB:

1. **Nhánh 1 — `Figshare` (`3.064` lát cắt T1-CE / `233 PID` thật):** Xác nhận **0% ảnh trùng lặp** và **0 cặp gần trùng khác bệnh nhân**. Đã chia phân tầng nghiêm ngặt theo `PID` tỷ lệ `70% / 15% / 15%` (**`2.151 Train` / `458 Val` / `455 Test`**, tương ứng **`162 / 34 / 37` bệnh nhân**) kèm chỉ số `5-fold CV` (`fold5`). Tập `Test` đã được khóa cứng trước khi huấn luyện.
2. **Nhánh 2 — `BRISC 2025` (`6.000` lát cắt T1-w / 4 lớp):** Kiểm toán thực nghiệm chứng minh bộ dữ liệu kế thừa rất sâu từ Figshare và chứa rò rỉ cấp bệnh nhân nghiêm trọng trong split công bố (`5.000/1.000`):
   - Phát hiện **`144` ảnh trùng hệt điểm ảnh nội bộ** (Lớp 1).
   - Truy vết thành công **`3.662 / 4.793` ảnh có khối u (`76,4%`)** thuộc về **`226 / 233` bệnh nhân Figshare** (sau Lớp 2 `NCC ≥ 0,98` + Lớp 3 `DINOv2 Cosine ≥ 0,965`).
   - Phát hiện **`637 / 992` ảnh kiểm thử công bố (`64,21%`)** nằm chung trong **`229` cụm bệnh nhân** với **`2.973` ảnh huấn luyện công bố**.
   - Đã thiết lập 2 phương án chia tách sạch 100% (`split` lọc bỏ ảnh train rò rỉ và **`split_2b` tái chia `70/15/15` theo cụm giữ trọn `5.856` ảnh sạch**).
3. **Nhánh 3 — `LGG-FLAIR` (`3.929` lát cắt FLAIR / `110 PID`):** Đã trích xuất kênh xung FLAIR chuẩn xác và khóa toàn bộ `110` bệnh nhân thành tập **`ood_test`** phục vụ đánh giá ngoại suy ngoài miền, tuyệt đối không trộn vào tập huấn luyện T1-CE.
4. **Kiểm chứng tự động bằng mã nguồn:** Câu lệnh `assert` kiểm tra giao tập `patient_or_cluster_id` rỗng trên cả 3 cặp (`train ∩ val = train ∩ test = val ∩ test = ∅`) đạt **`OK` tuyệt đối** cho cả `Figshare` và `BRISC` (`split` & `split_2b`).

---

## 2. Kết quả Chi tiết Đường ống Kiểm toán 3 Lớp

### 2.1. Lớp 1 — Toàn vẹn tệp gốc & Băm `SHA-256` kép (File + Cropped Pixels)
- **Kiểm tra toàn vẹn tải về:** `3.064` tệp `.mat` Figshare đọc và chuyển vị `.T` khớp `image.shape == mask.shape` 100%; `6.000` tệp ảnh BRISC khớp `SHA-256` với `manifest.csv` gốc (`0` lỗi lệch mã băm).

![Hình 1: Kiểm tra trực quan 10 cặp ảnh–mask Figshare sau chuyển vị .T](figures/m1/fig0_figshare_check_10.png)
*Hình 1: Kiểm tra trực quan 10 cặp ảnh–mask ngẫu nhiên (`seed = 42`) trên Figshare sau khi chuyển vị `.T` ma trận `.mat` — vùng tô đỏ xác nhận mặt nạ khối u khớp chính xác vị trí giải phẫu trên cả ảnh `512×512` và `256×256`.*

- **Băm `SHA-256` điểm ảnh sau cắt viền đen (`h_pix`):**

| Bộ dữ liệu | Tổng số lát cắt | Số `h_file` duy nhất | Số `h_pix` duy nhất | Bản sao trùng pixel nội bộ | Xử lý trong `master_manifest.csv` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Figshare` (Nhánh 1)** | 3.064 | 3.064 | 3.064 | **0** | Giữ nguyên 100% (`3.064` lát cắt) |
| **`BRISC 2025` (Nhánh 2)** | 6.000 | 5.950 | 5.856 | **144** *(136 train, 8 test)* | Gắn `dup_of`, chuyển sang `excluded_dup` |
| **`LGG-FLAIR` (Nhánh 3)** | 3.929 | 3.929 | 3.898 | **31** *(các lát rỗng đầu/cuối sọ)* | Giữ nguyên theo ca bệnh trong `ood_test` |
| *Giao thoa `h_pix` liên nguồn* | — | — | — | **0** *(do khác nén JPEG gốc)* | Cần Lớp 2 & Lớp 3 để truy vết xuyên nguồn |

### 2.2. Lớp 2 — Tương quan chéo chuẩn hóa `NCC ≥ 0,98` bất biến 8 hướng ($D_4$)
Đưa vùng nhu mô cắt viền về kích thước chuẩn `128×128`, chuẩn hóa Z-score và quét đủ 8 phép biến đổi xoay/lật nhị diện $D_4$:
- **Đối sánh nội bộ `Figshare × Figshare`:** Phát hiện **`0` cặp** vượt ngưỡng `0,98` (`0` dương tính giả giữa 233 bệnh nhân khác nhau).
- **Đối sánh xuyên nguồn `BRISC × Figshare`:** Truy vết trực tiếp **`2.086 / 6.000` ảnh BRISC** về **`204` mã `PID` gốc của Figshare** (phân bố theo lớp: `1.325` Pituitary, `532` Meningioma, `229` Glioma; phân vị 90% của điểm NCC đạt `0,99987`).
- **Đối sánh nội bộ `BRISC × BRISC`:** Phát hiện **`1.203` cặp gần trùng** (`1.201/1.203 = 99,83%` cùng nhãn bệnh lý), trong đó có **`416` cặp vắt ngang giữa tập `train` và `test` chính thức** (làm lộ `399/992 = 40,22%` tập test ngay từ Lớp 2).

### 2.3. Lớp 3 — Gom cụm Đặc trưng Sâu (`DINOv2 ViT-S/14`) hiệu chuẩn trên `PID` thật
Sử dụng mô hình nền tảng đóng băng `vit_small_patch14_dinov2.lvd142m` (`384` chiều, chuẩn hóa $L_2$) trên vùng nhu mô `224×224`:
- **Hiệu chuẩn ngưỡng khách quan trên `233 PID` Figshare:** Quét dải ngưỡng Cosine từ `0,920` đến `0,985` trên toàn bộ các cặp cùng lớp của Figshare. Tại **`t* = 0,965`**, độ chính xác ghép đúng cùng bệnh nhân đạt cực đại **`93,48%` (`43 / 46` cặp thuộc cùng `PID` thật)**, đồng thời kích thước cụm giả-PID lớn nhất trên BRISC đi vào vùng phẳng ổn định (**tối đa `14` lát cắt/cụm**, triệt tiêu hoàn toàn hiện tượng bắc cầu cụm khổng lồ so với mức `269` lát ở `t = 0,92`).
- **Kết quả hợp nhất sau Lớp 3 trên `5.856` ảnh BRISC sạch:**
  - Nối thêm **`1.235`** liên kết `BRISC → Figshare` (những ảnh bị co giãn tỷ lệ khung hình nhẹ khi tạo bộ Nickparvar khiến `NCC` điểm ảnh rơi xuống `0,92–0,979`) và **`291`** liên kết lát cắt liền kề nội bộ BRISC (cùng lớp & cùng mặt phẳng giải phẫu).
  - Tổng cộng **`3.662` ảnh BRISC** được xác định thuộc **`226` bệnh nhân Figshare**; phần còn lại gom thành `124` cụm đa ảnh và `1.854` cụm đơn lẻ (**tổng `2.204` cụm độc lập**).

| Ngưỡng Cosine (`DINOv2`) | Số cặp trên Figshare | Cặp đúng cùng `PID` | Precision cùng `PID` (%) | Tổng số cụm BRISC | Cỡ cụm giả-PID lớn nhất (BRISC) | Đánh giá chọn ngưỡng |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `0,920` | 9.773 | 2.077 | 21,25% | 903 | 269 *(Bắc cầu lỗi)* | Loại (dương tính giả cao) |
| `0,940` | 1.430 | 863 | 60,35% | 1.296 | 62 | Loại |
| `0,955` | 267 | 243 | 91,01% | 1.725 | 15 | Khá tốt |
| `0,960` | 122 | 113 | 92,62% | 1.930 | 14 | Ổn định |
| `0,965` *(Chọn)* | **46** | **43** | **93,48% *(Đỉnh)*** | **2.204** | **14 *(Vùng phẳng)*** | **Tối ưu cân bằng Precision & chống bắc cầu** |
| `0,970` | 14 | 13 | 92,86% | 2.532 | 14 | Bảo thủ hơn |

![Hình 2: Hiệu chuẩn ngưỡng Lớp 3 và xử lý rò rỉ BRISC 2025](figures/m1/fig2_leakage_audit_brisc.png)
*Hình 2: (A) Đường cong hiệu chuẩn ngưỡng Cosine `DINOv2 ViT-S/14` trên `233 PID` thật của Figshare đạt đỉnh Precision `93,48%` tại `t* = 0,965` với cỡ cụm giả-PID lớn nhất đi ngang ở `14` lát cắt; (B) Đối sánh phân bố ảnh BRISC 2025 giữa split gốc, `split` sạch và `split_2b`.*

![Hình 3: Mẫu 12 cặp lát cắt biên Lớp 3 trên BRISC 2025](figures/m1/fig3_layer3_border_pairs.png)
*Hình 3: Bằng chứng trực quan 12 cặp lát cắt biên trên BRISC 2025 (`NCC < 0,98` nên chưa bắt ở Lớp 2, nhưng `Cosine ≥ 0,965` ở Lớp 3) — xác nhận thuật toán bắt chính xác các lát cắt liền kề và bản lật ngang/co giãn nhẹ của cùng một bệnh nhân bị rò rỉ chéo giữa `train` và `test`.*

---

## 3. Thống kê Phân chia Tập mẫu Đã Đóng băng (`seed = 42`)

### 3.1. Nhánh 1 — Chuẩn vàng `Figshare` (Thước đo chính cho Mức 1, Mức 2 & Mức 3)

| Tập phân chia (`split`) | Số bệnh nhân (`PID`) | `Glioma` (`id=0`) | `Meningioma` (`id=1`) | `Pituitary` (`id=2`) | Tổng số lát cắt | Tỷ lệ lát cắt (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`train`** *(Gallery CBIR)* | **162** | 1.006 | 483 | 662 | **2.151** | **70,20%** |
| **`val`** *(Chỉnh siêu tham số)* | **34** | 213 | 107 | 138 | **458** | **14,95%** |
| **`test`** *(Khóa cứng / Query CBIR)* | **37** | 207 | 118 | 130 | **455** | **14,85%** |
| **Tổng cộng** | **233** | **1.426** | **708** | **930** | **3.064** | **100,0%** |

![Hình 4: Quy mô 3 nhánh dữ liệu và phân chia 70/15/15 theo PID trên Figshare](figures/m1/fig1_dataset_and_splits.png)
*Hình 4: (A) Quy mô và cơ cấu lớp của 3 nhánh dữ liệu thực nghiệm (`12.993` lát cắt); (B) Phân bố `Train / Val / Test` cân bằng theo lớp và tách biệt tuyệt đối `233 PID` trên chuẩn vàng Figshare.*

### 3.2. Nhánh 2 (`BRISC 2025`) & Nhánh 3 (`LGG-FLAIR`)
Sau đủ 3 lớp kiểm toán, trong split gốc của BRISC 2025 có tới **`637 / 992` ảnh `test` (`64,21%`)** chung cụm bệnh nhân với **`2.973` ảnh `train`**. Do đó `master_manifest.csv` cung cấp hai cột phân chia đã khử rò rỉ hoàn toàn:

| Nguồn & Chế độ chia | `train` | `val` | `test` / `ood_test` | `excluded_leak` | `excluded_dup` | Kiểm định `assert` 3 chiều |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BRISC — `split`** *(Giữ `test` chuẩn, lọc `train` lộ)* | 1.587 *(1.390 cụm)* | 304 *(246 cụm)* | 992 *(568 cụm)* | 2.973 *(229 cụm)* | 144 | **`PASSED` (`0` giao thoa)** |
| **BRISC — `split_2b`** *(Tái chia `70/15/15` theo cụm — Khuyến nghị)* | **4.138** *(1.543 cụm)* | **838** *(330 cụm)* | **880** *(331 cụm)* | 0 *(bảo toàn mẫu)* | 144 | **`PASSED` (`0` giao thoa)** |
| **LGG-FLAIR — `split`** *(Ngoại suy OOD)* | 0 | 0 | **3.929** *(110 `PID`)* | 0 | 0 | **Tách biệt 100% miền** |

---

## 4. Vấn đề Xin Ý kiến Phê duyệt của Giảng viên Hướng dẫn (Mốc M1)

1. **Về kiến trúc dữ liệu 3 nhánh:** Hướng sử dụng **Nhánh 1 (`Figshare` — 233 `PID` chuẩn)** làm thước đo cốt lõi xuyên suốt cả 3 tác vụ, tách riêng **Nhánh 2 (`BRISC 2025` — ưu tiên dùng `split_2b` bảo toàn `5.856` ảnh sạch sau lọc 3 lớp)** cho mở rộng 4 lớp và khóa **Nhánh 3 (`LGG-FLAIR`)** làm tập kiểm chứng ngoại suy ngoài miền đã đủ chặt chẽ để đóng băng chuyển sang giai đoạn huấn luyện mô hình ở Tuần 3 chưa ạ?
2. **Về thiết kế thí nghiệm đối chứng rò rỉ ở Tuần 3:** Trên `ResNet-50` (Figshare), em dự kiến chạy đối chứng trực tiếp giữa *chia ngẫu nhiên theo lát cắt (`random_split`)* và *chia theo bệnh nhân (`patient_split` trong `master_manifest.csv`)* trên cùng cấu hình huấn luyện để định lượng độ chênh lệch `Accuracy`, `Macro-F1` và `ECE` làm luận điểm mở đầu cho chương Thực nghiệm.

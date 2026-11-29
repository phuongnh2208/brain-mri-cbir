# Chiến lược Dữ liệu: Đặc điểm 3 Bộ Dữ liệu & Quy trình Chống Rò rỉ 3 Lớp

> **Vai trò tài liệu:** Tệp nguồn số 3 (`02_chien_luoc_du_lieu.md`) — chuẩn hóa bằng chứng kiểm toán phả hệ dữ liệu MRI não công khai, đặc tả 3 bộ/nhánh dữ liệu thực nghiệm (`Figshare`, `BRISC 2025`, `LGG-FLAIR` / `BraTS`) và quy trình làm sạch chống rò rỉ 3 lớp phục vụ khóa luận.

---

## 1. Kiểm toán Phả hệ & Bằng chứng Rò rỉ trên các Bộ MRI Công khai

### 1.1. Sai lầm trộn gộp cơ học và Phả hệ lồng ghép
Một lỗi phương pháp luận phổ biến trong nhiều công bố phân loại u não trên Kaggle (thường báo cáo độ chính xác 98%–99%) là xem các kho dữ liệu công khai như `Figshare`, `SARTAJ`, `Br35H`, `Nickparvar` và `BRISC` là những nguồn độc lập rồi gộp chung hoặc dùng các tập chia mặc định. Các kiểm toán nguồn gốc dữ liệu (*provenance audits*) công bố giai đoạn 2025–2026 đã chứng minh các kho này có **phả hệ lồng ghép trực tiếp**:

```mermaid
flowchart TD
    FIG["Figshare — Jun Cheng (2015–2017)<br/>3.064 ảnh T1-CE | 233 PID | 3 lớp u | 100% có Mask"]
    SAR["SARTAJ<br/>3.264 ảnh T1-w | 4 lớp | Không PID, Không Mask<br/>(Lớp Glioma bị gán nhãn sai nghiêm trọng)"]
    BR35["Br35H (2020)<br/>3.000 ảnh Axial JPEG | 1.500 Tumor / 1.500 Normal"]

    FIG -->|"Cung cấp ảnh u<br/>(thay thế Glioma lỗi)"| NICK["Nickparvar Brain Tumor MRI<br/>v1: 7.023 ảnh | v2: 7.200 ảnh<br/>Không PID, Không Mask, Rò rỉ nặng"]
    SAR -->|"82,9% tập ảnh nằm trong Nickparvar<br/>(đã bỏ lớp Glioma)"| NICK
    BR35 -->|"Cung cấp toàn bộ<br/>lớp No Tumor"| NICK
    NICK -->|"Kế thừa nền tảng ảnh & bổ sung<br/>4.793 Mask do bác sĩ hiệu đính"| BRISC["BRISC 2025 (Scientific Data, 02/2026)<br/>6.000 ảnh T1-w | 4 lớp | 4.793 Mask có u | Không PID"]
```

### 1.2. Bằng chứng định lượng về mức độ ô nhiễm dữ liệu (Kiểm toán 2026)
Hai nghiên cứu kiểm toán độc lập năm 2026 (*arXiv:2610.00421v1* và *Bassi, 2026*) đã lượng hóa chính xác quy mô rò rỉ trên các benchmark phổ biến:

| Cấp độ ô nhiễm / Rò rỉ | Bộ dữ liệu kiểm toán | Tỷ lệ phát hiện | Hệ quả học thuật trực tiếp |
| :--- | :--- | :---: | :--- |
| **Rò rỉ cấp độ bệnh nhân** *(Patient-level overlap)* | `SARTAJ` (ảnh truy vết được PID) | **100,0%** *(28/28)* | Toàn bộ ảnh kiểm thử truy vết được đều thuộc về bệnh nhân đã nằm trong tập huấn luyện. |
| **Rò rỉ cấp độ bệnh nhân** *(Patient-level overlap)* | `Nickparvar v1` (ảnh u truy vết được) | **100,0%** *(761/761)* | Khôi phục `PID` Figshare cho 4.586/5.023 ảnh u (91,3%) cho thấy 100% ca test đã lộ ở train. |
| **Rò rỉ cấp độ bệnh nhân** *(Patient-level overlap)* | `Nickparvar v2` (split chính thức) | **95,52%** *(192/201)* | Mô hình ghi nhớ cấu trúc hộp sọ/nhu mô riêng của từng bệnh nhân thay vì học hình thái khối u. |
| **Chồng lấn liên bộ dữ liệu** *(Cross-dataset overlap)* | `SARTAJ` nằm trong `Nickparvar` | **82,9%** | Tuyệt đối không được gộp chung `SARTAJ` hoặc `Nickparvar` với `Figshare`/`BRISC`. |
| **Ảnh gần trùng Test–Train** *(NCC ≥ 0,98)* | `Nickparvar` (split chính thức) | **28,8%** | Gần 1/3 tập kiểm thử có bản sao gần hệt trong tập huấn luyện. |
| **Ảnh trùng hệt từng byte / điểm ảnh** | `SARTAJ` / `Nickparvar v1` | **22,3%** *(byte)* / **16,5%** *(pixel)* | Trên `Nickparvar v1`, 216/1.311 ảnh test trùng hệt pixel với train (103 trùng byte, 113 bị nén lại JPEG). |

- **Bằng chứng sụp đổ hiệu năng ảo (Thí nghiệm đối chứng ResNet-18):**
  - Chỉ lọc bỏ ảnh trùng lặp nhưng không tách bệnh nhân gần như **không làm lộ sai lệch** (Accuracy thay đổi từ `99,22%` lên `99,42%`).
  - Khi chuyển sang **kiểm chứng chéo 5-fold tách biệt bệnh nhân (`patient-disjoint CV`)**, độ chính xác trên cùng 761 ảnh truy vết rơi từ **`99,12%` xuống `93,60%`** — tương đương **tỷ lệ lỗi thực tế tăng gấp `7,3 lần`** (từ `0,88%` lên `6,40%`), đồng thời sai số hiệu chuẩn `ECE` tăng vọt từ `0,0043` lên `0,0119` (xuất hiện 11 ca đoán sai nhưng độ tự tin `> 0,90`).

### 1.3. Hai cạm bẫy kỹ thuật trong tiền xử lý chống rò rỉ
1. **Giới hạn của Perceptual Hash (`pHash` / `dHash`) trên ảnh MRI não:** Do mọi lát cắt MRI sọ não đều là ảnh xám chụp cùng một cấu trúc giải phẫu ở tư thế tương đồng, các hàm băm tần số/gradient thô như `pHash` vừa gây **dương tính giả rất cao** giữa các bệnh nhân khác nhau, vừa **bỏ sót** các lát cắt liền kề của cùng một bệnh nhân hoặc ảnh bị xoay/cắt viền. *Quy tắc dự án: Cấm dùng `pHash` độc lập làm bộ lọc trùng.*
2. **Nhiễu nguồn–nhãn (*Source–Label Confound*):** Vì lớp `No Tumor` trong Nickparvar/BRISC chủ yếu lấy từ `Br35H` trong khi 3 lớp u lấy từ `Figshare`/`SARTAJ`, sự khác biệt về bảng lượng tử hóa JPEG, kích thước gốc và viền đen cho phép một bộ phân loại **chỉ đọc phần đầu tệp (`header-only probe`, không nhìn điểm ảnh)** phân biệt có u và không u với **`Balanced Accuracy = 0,959`**. Do đó, bắt buộc phải xóa sạch metadata và chuẩn hóa lại định dạng ảnh trước khi huấn luyện.

---

## 2. Đặc điểm 3 Bộ Dữ liệu Trọng tâm & Hệ quy chiếu 3 Nhánh

Khóa luận loại bỏ hoàn toàn việc sử dụng độc lập `Nickparvar`, `SARTAJ` và không trộn cơ học các nguồn khác chuỗi xung. Thay vào đó, dữ liệu trong thư mục `data/raw/` được tổ chức thành **3 bộ dữ liệu đại diện cho 3 nhánh thực nghiệm tách biệt vai trò** (kèm tùy chọn đối chứng ngoại suy `BraTS 2023`):

### 2.1. Bảng so sánh tổng hợp các bộ dữ liệu khảo sát

| Bộ dữ liệu | Vai trò trong khóa luận | Chuỗi xung & Mặt phẳng | Quy mô & Phân bố lớp | Mask phân đoạn | Mã bệnh nhân (`PID`) | Lưu ý kỹ thuật cốt lõi |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| **`Figshare` (Jun Cheng)**<br/>*(`data/raw/figshare`)* | **Nhánh 1 — Chuẩn vàng lõi**<br/>*(Core Leakage-Free)* | **T1-CE**<br/>*(Axial, Coronal, Sagittal)* | **3.064 ảnh** / **233 bệnh nhân**:<br/>• `Glioma`: 1.426<br/>• `Meningioma`: 708<br/>• `Pituitary`: 930 | **100% có mask**<br/>*(3.064 mask nhị phân trong `.mat`)* | **Có đầy đủ**<br/>*(`cjdata.PID`, 233 ca)* | Chuẩn vàng duy nhất có đồng thời nhãn u, mask và `PID` chuẩn. Tệp `.mat` lưu theo *column-major* → **bắt buộc chuyển vị `.T`**. Thiếu lớp `No Tumor`. |
| **`BRISC 2025`**<br/>*(`data/raw/brisc2025`)* | **Nhánh 2 — Bộ chuẩn 4 lớp**<br/>*(4-Class Benchmark)* | **T1-w / T1-CE**<br/>*(Axial, Coronal, Sagittal)* | **6.000 ảnh** *(5.000 train / 1.000 test)*:<br/>• `Glioma`: 1.401<br/>• `Meningioma`: 1.635<br/>• `Pituitary`: 1.757<br/>• `No Tumor`: 1.207 | **Có đầy đủ cho ảnh u**<br/>*(4.793 mask bác sĩ hiệu đính: 3.933 train + 860 test; 1.207 lát không u)* | **Không có** | Công bố trên *Scientific Data* (02/2026); Dice đồng thuận chuyên gia đạt `0,924` (4,8% hiệu đính). Kế thừa Nickparvar nên cần truy vết `PID` + gom cụm khi đánh giá nghiêm ngặt. |
| **`LGG MRI Segmentation`**<br/>*(`data/raw/lgg_flair`)* | **Nhánh 3 — Ngoại suy OOD**<br/>*(Cross-Sequence Test)* | **FLAIR**<br/>*(Axial, định dạng `.tif`)* | **3.929 lát cắt** / **110 bệnh nhân**:<br/>• Có u: 1.373 *(34,9%)*<br/>• Lát rỗng: 2.556 *(65,1%)* | **100% có tệp mask**<br/>*(3.929 tệp `*_mask.tif` vùng bất thường FLAIR)* | **Có đầy đủ**<br/>*(110 thư mục bệnh nhân TCIA)* | Chỉ chứa **Lower-Grade Glioma** trên xung **FLAIR**. **Tuyệt đối cấm trộn vào tập train T1-CE** để tránh đường tắt chuỗi xung (*modality-label shortcut*). |
| *`BraTS 2021 / 2023`*<br/>*(Tùy chọn Nhánh 3)* | *Bổ sung ngoại suy đa trung tâm (Mức 3)* | *3D NIfTI đa chuỗi (trích 200–300 lát 2D `T1c`), **đã tách sọ*** | *GLI (1.470 ca) & MEN (1.000 train / 141 val)* | *Có mask 3D đa vùng (`ET`, `NETC`, `SNFH`)* | *Có (theo mã ca bệnh)* | *Đã qua bước `skull-stripping` và thiếu lớp `Pituitary` → chỉ dùng đánh giá độ bền ngoại suy (OOD).* |
| *`Nickparvar` / `SARTAJ` / `Br35H`* | **Không dùng độc lập / Không trộn thô** | *T1-w JPEG đa kích thước* | *7.023–7.200 / 3.264 / 3.000 ảnh* | *Không có mask 3 loại u* | *Không có* | *Chứa rò rỉ bệnh nhân 95,5%–100%, lỗi nhãn Glioma (SARTAJ) và nhiễu header JPEG (Br35H).* |

### 2.2. Đặc tả kỹ thuật từng Nhánh dữ liệu trong thực nghiệm
1. **Nhánh 1 — Chuẩn vàng Tách Bệnh nhân (`Figshare`):**
   - **Quy tắc đọc tệp `.mat` bắt buộc:** Ưu tiên mở bằng `h5py` (định dạng MATLAB v7.3), fallback sang `scipy.io.loadmat`. Thực hiện chuyển vị `.T` cho cả `cjdata['image']` và `cjdata['tumorMask']`, kiểm tra `assert image.shape == mask.shape`, và giải mã mảng ký tự `cjdata['PID']` thành chuỗi định danh sạch (không để mảng mã ASCII thô).
   - **Ánh xạ nhãn gốc:** Trong Figshare gốc, `1 = meningioma`, `2 = glioma`, `3 = pituitary`. Mọi chuyển đổi sang chỉ số lớp nội bộ (`0, 1, 2`) chỉ được khai báo tại **một dictionary duy nhất trong `configs/`**, cấm hardcode rải rác trong các script.
   - **Vai trò:** Là thước đo khoa học chính thức và bắt buộc ở mọi mức độ hoàn thành khóa luận cho cả Phân lớp, Phân đoạn và CBIR.
2. **Nhánh 2 — Bộ chuẩn 4 lớp hợp nhất (`BRISC 2025`):**
   - Giải quyết triệt để bài toán thực tế có lớp bình thường (`No Tumor`), đồng thời đảm bảo **100% lát cắt mang khối u đều có mask chuẩn** để so sánh công bằng Phương án A và Phương án B ở bài toán CBIR cũng như kiểm định cổng lọc `No-Tumor Gate` và chỉ số `False Mask Rate (FMR)`.
   - Khi thực nghiệm ở mức mở rộng, báo cáo song song **(2a)** Split công bố `5.000 / 1.000` (trích `15%` từ train làm `val`) để đối sánh trực tiếp với các bài báo 2025–2026 và **(2b)** Split tái cấu trúc sau khi truy vết `PID` Figshare + gom cụm đặc trưng.
3. **Nhánh 3 — Kiểm chứng Ngoại suy Ngoài miền (`LGG-FLAIR` & `BraTS 2023`):**
   - **Cơ sở vật lý MRI cấm trộn dữ liệu:** Xung **T1-CE** (tiêm thuốc đối quang từ Gadolinium) làm sáng lõi u nơi hàng rào máu–não bị phá vỡ, trong khi xung **FLAIR** triệt tiêu tín hiệu dịch não tủy để làm nổi bật vùng phù nề quanh u (*peritumoral edema*). Nếu gộp `LGG-FLAIR` (chỉ có nhãn Glioma) vào tập phân lớp `T1-CE`, mạng học sâu sẽ học đường tắt nhận diện kiểu xung FLAIR để suy ra nhãn Glioma thay vì học đặc trưng bệnh lý.
   - **Vai trò:** Giữ tách biệt 100% làm tập kiểm thử **Out-of-Distribution (OOD / Zero-shot Domain Generalization)** nhằm đánh giá độ bền đặc trưng của Foundation Models (`DINOv2`, `BiomedCLIP`) so với CNN truyền thống khi đổi chuỗi xung hoặc gặp ảnh đã tách hộp sọ (`BraTS`).

---

## 3. Quy trình Chống Rò rỉ 3 Lớp & Chuẩn hóa Dữ liệu (5 Bước)

Trước khi phân chia `train / val / test`, toàn bộ dữ liệu đầu vào phải đi qua đường ống làm sạch 5 bước cố định:

```mermaid
flowchart LR
    RAW["Dữ liệu thô<br/>(.mat / .jpg / .tif)"] --> L1["Lớp 1: SHA-256 Kép<br/>(Luồng byte & Pixel cắt viền)"]
    L1 --> L2["Lớp 2: NCC ≥ 0,98<br/>(8 hướng D4 & Khôi phục PID)"]
    L2 --> L3["Lớp 3: Embedding Clustering<br/>(Gom cụm giả-PID không nhãn)"]
    L3 --> S4["Bước 4: Xuất PNG 8-bit sạch<br/>(Cắt phân vị 1–99%, xóa EXIF/JPEG)"]
    S4 --> S5["Bước 5: master_manifest.csv<br/>(Chia 70/15/15 theo nhóm & Assert)"]
```

### Lớp 1 — Băm `SHA-256` kép trên tệp gốc và ma trận điểm ảnh giải mã
- **Băm lần 1 (Byte-level):** Tính `SHA-256` trực tiếp trên luồng byte của tệp gốc để loại bỏ ngay các bản sao vật lý trùng hệt từng byte.
- **Băm lần 2 (Decoded Pixel-level):** Giải mã ảnh về mảng mức xám 2D (đã chuyển vị `.T` chuẩn xác với tệp `.mat`), xác định khung bao hộp sọ/nhu mô để cắt bỏ viền đen thừa xung quanh, sau đó tính `SHA-256` lần hai trên mảng điểm ảnh nhằm bắt toàn bộ các cặp ảnh trùng nội dung nhưng bị lưu/nén lại ở định dạng khác.

### Lớp 2 — Đối chiếu tương quan chéo chuẩn hóa (`NCC ≥ 0,98`) bất biến 8 hướng & Truy vết `PID`
- Đưa khung bao nhu mô não của các ảnh về kích thước chuẩn gọn nhẹ **`128×128`** (tránh nghẽn cổ chai CPU khi đối sánh chéo hàng nghìn cặp).
- Tính hệ số tương quan chéo chuẩn hóa (**Normalized Cross-Correlation — `NCC`**) giữa từng ảnh cần kiểm tra với toàn bộ kho `Figshare` gốc trên đầy đủ **8 phép biến đổi đối xứng của nhóm nhị diện $D_4$** (4 góc xoay `0°`, `90°`, `180°`, `270°` × 2 trạng thái lật).
- **Ngưỡng quyết định $\rho \ge 0.98$:** Đã được kiểm chứng thực nghiệm giữ ổn định số cặp phát hiện trong dải `[0.98, 0.995]` và đạt **0% dương tính giả** trên tập đối chứng âm. Mọi ảnh khớp với Figshare lập tức được khôi phục mã `PID` gốc (`1` đến `233`) để gom nhóm tuyệt đối theo bệnh nhân.

### Lớp 3 — Gom cụm lân cận bằng Vector Đặc trưng Sâu (*Embedding Clustering*)
- Đối với các ảnh không có `PID` gốc và không khớp Figshare (ví dụ lớp `no_tumor` kế thừa từ Br35H hoặc phần ảnh còn lại trong BRISC 2025), trích xuất vector đặc trưng từ một backbone đóng băng (`ResNet-50` hoặc `DINOv2` pretrained) và tính ma trận **Cosine Similarity**.
- Xác định ngưỡng ghép cặp thông qua kiểm tra trực quan thủ công trên 50–100 cặp biên, sau đó gom các ảnh liên quan thành các thành phần liên thông đồ thị gọi là **cụm giả bệnh nhân (`pseudo-patient cluster`)**. Mỗi cụm được gán một mã `patient_or_cluster_id` duy nhất và bắt buộc nằm trọn vẹn trong một tập chia duy nhất.

### Bước 4 — Chuẩn hóa định dạng `PNG 8-bit` và Triệt tiêu dấu vết nguồn
- Chuẩn hóa dải động cường độ sáng của từng lát cắt bằng phương pháp **cắt phân vị ngoại lai `1%–99%`** (*percentile clipping*, ghi rõ trong tệp cấu hình YAML) rồi đưa về dải `[0, 255]` kiểu `uint8`.
- Lưu toàn bộ ảnh sạch sang định dạng **`PNG 8-bit` không nén mất mát**, loại bỏ hoàn toàn header, EXIF và bảng lượng tử hóa JPEG nhằm triệt tiêu tận gốc hiện tượng *Source–Label Confound*.

### Bước 5 — Lập bảng ánh xạ trung tâm `master_manifest.csv`
Mọi script huấn luyện, đánh giá và lập chỉ mục CBIR chỉ được phép đọc đường dẫn, nhãn và phân chia tập từ tệp duy nhất `data/processed/master_manifest.csv` với cấu trúc cột chuẩn hóa:

| Tên cột | Kiểu dữ liệu / Giá trị mẫu | Ý nghĩa và Quy ước bắt buộc |
| :--- | :--- | :--- |
| `image_id` | `str` (`figshare_0001`, ...) | Mã định danh duy nhất của từng lát cắt đã làm sạch. |
| `source_dataset` | `str` (`figshare`, `brisc2025`, `lgg_flair`) | Nguồn gốc bộ dữ liệu phục vụ lọc theo nhánh thực nghiệm. |
| `patient_or_cluster_id` | `str` (`fig_pid_100560`, `brisc_cl_042`) | Mã `PID` thật hoặc mã cụm giả-PID — **khóa nhóm duy nhất để chia tập**. |
| `sequence` | `str` (`T1-CE`, `T1`, `FLAIR`) | Chuỗi xung cộng hưởng từ; dùng để chặn trộn nhầm FLAIR vào T1-CE. |
| `plane` | `str` (`axial`, `coronal`, `sagittal`, `unknown`) | Mặt phẳng giải phẫu của lát cắt. |
| `class_label` | `str` (`glioma`, `meningioma`, `pituitary`, `no_tumor`) | Nhãn bệnh lý chuẩn hóa dạng chuỗi rõ nghĩa. |
| `has_mask` | `bool` (`True` / `False`) | Cờ xác nhận lát cắt có tệp mask đi kèm hay không. |
| `is_empty_mask` | `bool` (`True` / `False`) | `True` nếu mask toàn điểm `0` (lát cắt không có u); dùng để tách `Tumor-Only Dice` và `FMR`. |
| `image_path` / `mask_path` | `str` (đường dẫn tương đối) | Đường dẫn tương đối tới tệp PNG 8-bit của ảnh và mask nhị phân. |
| `split` | `str` (`train`, `val`, `test`, `ood_test`) | Nhãn phân chia tập đã đóng băng trước khi bắt đầu huấn luyện. |

---

## 4. Quy tắc Phân chia Tập mẫu, Khóa Tập Test & Kiểm định Tự động

1. **Phân chia phân tầng theo nhóm bệnh nhân (`Group-Stratified Split`):**
   - Sử dụng `StratifiedGroupKFold` (5-fold CV theo `patient_or_cluster_id`) hoặc chia cố định theo tỷ lệ mục tiêu **`70% Train / 15% Val / 15% Test`** đồng thời cân đối tỷ lệ các loại khối u (trên Figshare 233 ca tương ứng xấp xỉ **`~163 / 35 / 35` bệnh nhân**).
2. **Chốt kiểm tra tự động bằng `assert` trong mã nguồn:**
   - Mọi script chia tập, `DataLoader` và bộ lập chỉ mục `FAISS` bắt buộc thực thi câu lệnh kiểm tra giao tập rỗng trước khi chạy:
     ```python
     assert not (set(train_pids) & set(val_pids))
     assert not (set(train_pids) & set(test_pids))
     assert not (set(val_pids) & set(test_pids))
     ```
   - Đối với Tác vụ C (CBIR), kiểm tra bổ sung `assert not (set(gallery_pids) & set(query_pids))`.
3. **Nguyên tắc bất khả xâm phạm của tập `Test`:**
   - Tập `test` được đóng băng ngay từ cuối Tuần 2 (Mốc M1). **Tuyệt đối không dùng tập `test`** để chọn siêu tham số, epoch dừng sớm (`early stopping`), ngưỡng nhị phân hóa mask $\tau$, biên mở rộng ROI hay trọng số lai ghép $\alpha$ — mọi lựa chọn bắt buộc thực hiện trên tập `val`.
   - Tập `test` chỉ được mở đánh giá cuối cùng sau khi cố định tệp cấu hình YAML, ghi nhận mã băm `git commit` và `seed`.
4. **Quy ước riêng cho thí nghiệm đối chứng rò rỉ:**
   - Để chứng minh thực nghiệm tác hại của việc chia ngẫu nhiên theo lát cắt trước hội đồng, khóa luận chỉ thực hiện **một thí nghiệm đối chứng có kiểm soát** trên `ResNet-50` (so sánh chia ngẫu nhiên theo ảnh vs. chia theo `PID` trên Figshare). Tệp cấu hình và log của lượt chạy này phải gắn nhãn tường minh `random_split_leakage_control` để không bao giờ lẫn vào bảng kết quả chính thức hay kho tra cứu CBIR.

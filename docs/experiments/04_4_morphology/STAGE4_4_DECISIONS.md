# STAGE4_4_DECISIONS.md — Quyết định Nghiên cứu & Phiên bản Giao thức (`4.4.2.1-v1`)

- **Phiên bản giao thức:** `4.4.2.1-v1` (khóa cấu hình tại `configs/morphology.yaml`, `seed = 20261220`)
- **Trạng thái:** Đã triển khai và kiểm thử đơn vị + smoke trên tập con Train (`PROTOCOL LOCKED`).
- **Tài liệu nguồn:** `STAGE4_4_PROTOCOL.md`, `STAGE4_4_HANDOFF.md`.

---

## 1. Phạm vi và Giới hạn Diễn giải

1. **Phạm vi hình học 2D:** Thực nghiệm chỉ đo lường mức độ tương đồng hình học đường bao khối u trên lát cắt MRI 2D đã hiển thị (diện tích tương đối, độ kéo dài, độ lồi, độ tròn). **Không** khẳng định tương đồng lâm sàng, kích thước vật lý thực (mm/cm²) do thiếu thông tin pixel spacing, và **không** khẳng định hình thái 3D.
2. **Chấm mù bởi bác sĩ (Blinded Clinician Rating):** Nằm ngoài phạm vi bắt buộc của giai đoạn đánh giá hình học 2D hiện tại. Đây là hạn chế được ghi nhận tường minh; mọi kết luận chỉ dừng ở độ tương đồng hình học đường bao chuẩn (GT mask proxy) cho đến khi có đánh giá lâm sàng độc lập.
3. **Tính độc lập của bộ chấm (Anti-Leakage):** Thứ hạng truy xuất hoàn toàn do embedding và độ tương đồng cosine của encoder (từ cache FP32 L2 đã kiểm ở Giai đoạn 4.2) quyết định. Ground-truth mask **chỉ** được sử dụng tại bộ chấm để tính khoảng cách hình thái và gain; tuyệt đối không dùng đặc trưng hình học từ GT mask để rerank hoặc thay đổi thứ tự của Global Retrieval.

---

## 2. Quyết định về Đặc trưng Hình học (`cbir/morphology_features.py`)

| Đặc trưng | Trạng thái | Định nghĩa triển khai | Ghi chú |
| :--- | :---: | :--- | :--- |
| **Log normalized tumor area** | Giữ (Chính) | $\ln(\text{area} / (H \cdot W))$ | Giữ trong protocol chính; bổ sung sensitivity `without_area` để kiểm tra ảnh hưởng trường nhìn (FOV). |
| **Eccentricity** | Giữ (Chính) | $\sqrt{1 - \lambda_{\min}/\lambda_{\max}}$ từ ma trận hiệp phương sai tọa độ $(x, y)$ (`bias=True`) | Bất biến với phép quay và lật trong sai số raster hóa. |
| **Solidity** | Giữ (Chính) | $\text{area} / \text{area}(\text{convex\_hull})$ | Đo độ lồi của đường bao. |
| **Circularity** | Giữ (Chính) | $4\pi \cdot \text{area} / P_{\text{Crofton}}^2$ | Chu vi Crofton 4 hướng (trục + chéo $/ \sqrt{2}$, nhân $\pi/8$). |
| **Boundary irregularity** | Sensitivity | $P_{\text{Crofton}}(\text{mask}) / P_{\text{Crofton}}(\text{hull})$ | Dùng thay thế nhóm biên trong biến thể `irregularity`. |
| **Centroid** | **Loại** | — | Loại khỏi endpoint chính do thiếu thông tin mặt phẳng cắt và hướng ảnh thống nhất. |
| **Aspect Ratio** | **Loại** | — | Không đưa vào endpoint chính (xem phân biệt toán học bên dưới). |

### Phân biệt Toán học: Ellipse Axis Ratio vs. Bounding-Box Aspect Ratio

- **Ellipse axis ratio** ($r = b/a = \sqrt{\lambda_{\min}/\lambda_{\max}} \in (0, 1]$): Tương đương toán học **1-1 (đơn điệu chặt)** với eccentricity qua quan hệ $e = \sqrt{1 - r^2}$. Đưa thêm đại lượng này vào cùng eccentricity sẽ gây trùng lặp thông tin hoàn toàn.
- **Axis-aligned bounding-box aspect ratio** ($w/h$ hoặc $\min(w, h)/\max(w, h)$): **Không** tương đương toán học với eccentricity vì phụ thuộc mạnh vào góc quay $\theta$ của khối u so với trục ảnh (ví dụ: một hình ellipse dẹt xoay $45^\circ$ có bounding-box aspect ratio gần bằng $1$ trong khi eccentricity tiến gần $1$). Do đó, bounding-box aspect ratio bị loại vì không bất biến với phép quay chứ không phải vì tương đương với eccentricity.

### Chính sách Mask Nhiều Thành phần và Kiểm soát Chất lượng (QC)

- **Chính (`full=False`):** Sử dụng thành phần liên thông lớn nhất (**8-connectivity**, `cv2.connectedComponentsWithStats(..., connectivity=8)`). Khi có nhiều thành phần cùng diện tích lớn nhất (hòa diện tích), chọn thành phần có pixel đầu tiên xuất hiện sớm nhất theo thứ tự quét hàng (row-major: trên xuống dưới, trái sang phải) để đảm bảo tính xác định 100%.
- **Phân tích độ nhạy (`full=True`, biến thể `full_mask`):** Giữ toàn bộ các thành phần của mask.
- **Ghi nhận QC:** Mọi ảnh đều lưu `valid`, `reason` (`not_binary_2d`, `empty`, `degenerate`, `dimension_mismatch`), `components`, `removed_fraction`, `touches_edge`, và `mask_sha256`. Các mask rỗng, không phải nhị phân 2D, có `< 3` pixel hoặc trị riêng hiệp phương sai $\le 0$ được đánh dấu `valid=False`.

---

## 3. Chuẩn hóa, Khoảng cách, Gain và Chỉ số (`morphology_relevance.py`, `morphology_metrics.py`)

1. **Chuẩn hóa chỉ từ Train:** `median` và `IQR = Q75 - Q25` chỉ được fit trên các ảnh hợp lệ của tập `train` (`assert frame.split.eq("train").all()`). Tuyệt đối không fit lại trên Validation hay Test.
2. **Chính sách khi `IQR == 0`:** Tự động loại biến có `IQR == 0` khỏi trọng số và tái chuẩn hóa đều trọng số các biến còn lại trong cùng nhóm (hoặc giữa các nhóm còn lại nếu cả nhóm bị loại); báo lỗi `ValueError` nếu toàn bộ các nhóm đều có `IQR == 0`.
3. **Công thức khoảng cách chính (`main`):**
   $$d(q, g) = \frac{1}{3}\Delta_{\text{log\_area}} + \frac{1}{3}\Delta_{\text{eccentricity}} + \frac{1}{3}\cdot\frac{\Delta_{\text{solidity}} + \Delta_{\text{circularity}}}{2}$$
   trong đó $\Delta_k = |x_{q,k} - x_{g,k}| / \text{IQR}_k$.
4. **Gain chính (Continuous):** $G = \exp(-d) \in (0, 1]$, sử dụng trực tiếp làm gain trong DCG (không áp dụng $2^G - 1$).
5. **Gain phụ (Graded 3/2/1/0):** Xác định theo tứ phân vị $(Q_{25}, Q_{50}, Q_{75})$ (và biến thể sensitivity `graded_20_80` dùng $Q_{20}, Q_{50}, Q_{80}$) của khoảng cách các cặp ảnh **Train cùng lớp, khác PID**.
6. **Endpoint chính & phụ:**
   - **Chính:** Image-level morphological `nDCG@10` trong cùng loại u (gain liên tục, lọc toàn bộ 2.151 ảnh gallery theo cùng lớp, giữ nguyên thứ tự cosine của encoder, không giao PID).
   - **Phụ:** `nDCG@5`, `Mean distance@5`, `Mean distance@10`, `Patient-diverse`, `Macro-average` theo loại u, `Patient-level` trung bình theo PID query, và phân tầng theo tứ phân vị diện tích Train (`area_strata.csv`).
   - **Patient-diverse:** Mỗi PID gallery chỉ xuất hiện 1 lần bằng lát cắt có **cosine similarity cao nhất của encoder** (tuyệt đối không chọn đại diện bằng GT gain). `IDCG` độc lập với encoder được tính bằng cách lấy gain lớn nhất của mỗi PID hợp lệ rồi sắp giảm dần.
7. **Tập biến thể độ nhạy đã đăng ký trước (12 biến thể):** `main`, `without_area`, `without_eccentricity`, `without_solidity`, `without_circularity`, `without_boundary`, `double_area`, `double_eccentricity`, `double_boundary`, `irregularity`, `full_mask`, `graded_20_80` — tất cả chạy trên cùng tập ứng viên hợp lệ và tái chuẩn hóa tổng trọng số bằng `1.0`.


Quy tắc 4.4.2.1: báo cáo toàn bộ Pareto frontier trên semantic mAP và morphological nDCG@10 cùng mọi encoder đồng dẫn đầu từng trục. Không gộp điểm có trọng số, không dùng Test để chọn và chưa khóa một encoder cho Adaptive Fusion.

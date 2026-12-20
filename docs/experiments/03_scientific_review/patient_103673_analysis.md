# Phân tích bệnh nhân fig_103673 (Cập nhật Giai đoạn 3.1)

Script: [stage3_patient_103673.py](../../../train/stage3_patient_103673.py).
Bảng đối chiếu chi tiết: `patient_103673_slices.csv` (18 lát Figshare), `patient_103673_verified.csv` (37 ảnh BRISC đối chiếu NCC, DINOv2 cosine và nguồn liên kết), `patient_103673_evidence.json`, `figshare_mask_geometry.csv`. Không sửa nhãn.

## A. Bằng chứng thực tế

### 1. Thông tin 18 lát Figshare
| Hạng mục | Kết quả |
|---|---|
| Lát cắt | 18 ảnh: `figshare_36–41`, `254–260`, `496–500` (3 cụm chỉ số liên tiếp), tất cả ở split `test` |
| Nhãn `.mat` (`cjdata.label`) | `1 = meningioma` cho 18/18; `cjdata.PID = 103673` cho 18/18 |
| Manifest | `class_label=meningioma`, `label_id=1` cho 18/18 — khớp `.mat` và class mapping (`0: glioma, 1: meningioma, 2: pituitary`) |
| Mặt nạ | Có mask hợp lệ 18/18; diện tích 0.52%–1.41% ảnh (TB 1.06%) |
| Vị trí | Tâm mask `y ≈ 0.41–0.51`, `x ≈ 0.47–0.51` → sát đường giữa, trung tâm ảnh |
| So sánh hình học (3.064 lát Figshare) | Meningioma: diện tích TB 1.8%, tâm `x = 0.52 ± 0.12`; Pituitary: 0.8%, `x = 0.47 ± 0.04`, `y = 0.50 ± 0.08`. PID này nằm trong vùng phân bố của pituitary. 10 PID gần nhất theo tâm: 5 pituitary, 4 glioma, 1 meningioma |
| Mặt cắt | Manifest `plane=unknown`. Trong 36 ảnh BRISC liên kết hợp lệ (tập C) có đủ nhãn `axial` / `coronal` / `sagittal` → 3 cụm chỉ số nhiều khả năng tương ứng 3 mặt cắt |
| 3 cặp xung đột nhãn Figshare–BRISC | Không liên quan (cả 3 cặp đều thuộc `fig_101127`, split `train`) |
| Dự đoán & xác suất | Cả 3 mô hình dự đoán `pituitary` 18/18. `p(pituitary)` TB: ResNet 0.925, ConvNeXt 0.930, Swin 0.942; `p(meningioma)` TB: 0.054 / 0.050 / 0.041; confidence min: 0.87 / 0.87 / 0.92 |
| ConvNeXt | Xác suất gần như cố định `0.020 / 0.045 / 0.935` trên đa số lát — mức trần do label smoothing 0.1 |

### 2. Đối chiếu liên kết BRISC (đã sửa lỗi lọc `ncc_fig_pid`, không cộng trùng)

Trước đó ở GĐ3, lọc theo `ncc_fig_pid == fig_103673` đã gộp cả ảnh có `NCC < 0.98` (trong `build_manifest.py`, `ncc_fig_pid` luôn ghi PID có NCC cao nhất bất kể giá trị NCC). Kết quả kiểm tra lại theo từng tập hợp (chi tiết từng ảnh ở `patient_103673_verified.csv`):

| Tập hợp | Định nghĩa | Số ảnh | Nhãn BRISC |
|---|---|---|---|
| **A** | Tất cả ảnh BRISC có `ncc_fig_pid == fig_103673` | **37** | 37 `meningioma` |
| **B** | Ảnh có `ncc_fig_pid == fig_103673` **và** `NCC >= 0.98` | **28** | 28 `meningioma` |
| **C** | Ảnh thuộc `patient_or_cluster_id == fig_103673` sau lớp 3 (không trùng pixel) | **36** | 36 `meningioma` |
| **D** | Ảnh liên kết trực tiếp DINOv2 (`cos >= 0.965`, cùng lớp, trong tập C) | **34** (26 giao B + 8 mới ở L3) | 34 `meningioma` |
| **E** | Ảnh liên kết gián tiếp qua cụm (trong C nhưng không NCC ≥ 0.98 và không DINOv2 trực tiếp) | **0** | — |
| **F** | Ảnh bị loại do trùng pixel (`excluded_dup` hoặc `dup_of` trỏ vào cụm) | **0** | — |

**Phân rã rời nhau (không cộng trùng) của 37 ảnh tập A:**
- **Liên kết hợp lệ thuộc `fig_103673` (Tập C = 36 ảnh):**
  1. Liên kết trực tiếp Lớp 2 (`NCC >= 0.98`): **28 ảnh** (gồm 26 ảnh đồng thời có `DINOv2 cos >= 0.965` và 2 ảnh chỉ đạt `NCC >= 0.98`).
  2. Liên kết trực tiếp Lớp 3 (`NCC < 0.98` nhưng `DINOv2 cos >= 0.965` với lát của `fig_103673`): **8 ảnh** (`NCC ∈ [0.9507, 0.9791]`, `DINOv2 cos ∈ [0.9722, 0.9933]`).
  3. Liên kết gián tiếp qua cụm: **0 ảnh**.
  - Kiểm tra tổng: `28 + 8 + 0 = 36`.
- **Không có liên kết hợp lệ (Tập A \ C = 1 ảnh):**
  - `brisc2025_train_02284_me_sa_t1`: chỉ đạt `NCC = 0.603845`, `DINOv2 cos = 0.856858`, thuộc cụm `brisc_cl_00955` (split `train`), không thuộc `fig_103673`.

Như vậy, có **28 ảnh** liên kết mạnh qua `NCC >= 0.98` và **36 ảnh** liên kết hợp lệ sau Lớp 3 (không phải 37); cả 28/28 và 36/36 đều đồng thuận nhãn `meningioma`.

## B. Giả thuyết (chưa kiểm chứng, không phải chẩn đoán y khoa)

1. **Lối tắt hình học/vị trí:** mô hình có thể học quy luật thống kê "khối u nhỏ, bắt thuốc mạnh, nằm đường giữa vùng hố yên ⇒ pituitary". Một u màng não nhỏ gần vùng yên/cạnh yên vi phạm quy luật này.
2. **Thiếu mẫu tương tự trong Train:** rất ít ca `meningioma` có hình học tương đương (chỉ 1/10 láng giềng gần nhất theo tâm mask là `meningioma`).
3. **Khả năng sai nhãn gốc thấp** vì `.mat`, manifest và 28 ảnh BRISC khớp `NCC >= 0.98` (36 ảnh sau Lớp 3) đều thống nhất `meningioma`; tuy nhiên chỉ bác sĩ chẩn đoán hình ảnh mới có thể kết luận y khoa.

## C. Kiểm chứng đề xuất (không dùng để chỉnh mô hình trên Test)

- Quan sát bản đồ Grad-CAM++ (bản đã sửa) trên các lát của `fig_103673` để xem mô hình tập trung vào khối u hay cấu trúc lân cận vùng hố yên (đã xuất hình đối chiếu trong GĐ3.1).
- Truy vấn CBIR bằng các lát này ở GĐ sau để kiểm tra phân bố lớp của láng giềng gần nhất trong không gian đặc trưng.

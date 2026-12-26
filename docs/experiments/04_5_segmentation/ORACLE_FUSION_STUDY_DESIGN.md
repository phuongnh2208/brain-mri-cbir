# Thiết kế Nghiên cứu Oracle Study: Fixed Fusion vs. Oracle Per-Query (Nhiệm vụ 4.3)

> **Trạng thái:** TÀI LIỆU THIẾT KẾ (CHƯA TRIỂN KHAI HOẶC HUẤN LUYỆN ADAPTIVE GATING; CHƯA KẾT LUẬN ADAPTIVE GATING HIỆU QUẢ).
> **Điều kiện tiên quyết:** Chỉ chạy sau khi chốt encoder chính thức và hoàn tất 4 nhánh ROI Retrieval trên Official Validation (`458` ảnh / `34` PID). Tập **Test đóng**.

---

## 1. Động lực Khoa học & Giả thuyết Cần Kiểm chứng

Trước khi đầu tư xây dựng mô hình **Adaptive Gating** (hoặc chạy 5-fold OOF phân đoạn tốn kém), cần kiểm định giới hạn trên thực nghiệm (*empirical upper bound*) bằng **Oracle Study** trên Official Validation:
- Liệu việc thay đổi trọng số kết hợp $w_{\text{roi}} \in [0.0, 1.0]$ theo từng truy vấn có thực sự mang lại biên lợi ích có ý nghĩa thống kê so với một trọng số cố định tối ưu $w^*_{\text{fixed}}$ hay không?
- Nếu khoảng cách Oracle − Fixed quá nhỏ (hoặc CI 95% theo PID chứa `0`), thì Adaptive Gating không có đủ dư địa cải thiện và nên giữ Fixed Hybrid Fusion đơn giản, ổn định hơn.

---

## 2. Công thức Hợp nhất & Lưới Trọng số

Với mỗi truy vấn $q$ và ảnh thư viện $g$:
$$S(q, g; w) = (1 - w) \cdot S_{\text{global}}(q, g) + w \cdot S_{\text{roi}}(q, g)$$
trong đó:
- $S_{\text{global}}(q, g) = \langle \hat{e}_{\text{global}}(q), \hat{e}_{\text{global}}(g) \rangle \in [-1, 1]$ (đã chuẩn hóa $L_2$).
- $S_{\text{roi}}(q, g) = \langle \hat{e}_{\text{roi}}(q), \hat{e}_{\text{roi}}(g) \rangle \in [-1, 1]$ (từ nhánh ROI tốt nhất trên Validation, ví dụ Cropped ROI `+20%` kèm fallback).
- Lưới trọng số rời rạc: $w \in \{0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0\}$ (**11 mức**, bước `0.1`).

---

## 3. Định nghĩa Hai Mốc So sánh

1. **Fixed Fusion ($w^*_{\text{fixed}}$):**
   - Chọn một trọng số chung duy nhất $w^* \in \{0.0, 0.1, \dots, 1.0\}$ tối đa hóa mục tiêu trung bình trên toàn tập Validation (đánh giá **riêng biệt** hai trục):
     - Trục Ngữ nghĩa: $w^*_{\text{sem}} = \arg\max_w \text{Mean}_{q} \text{AP}(q; w)$.
     - Trục Hình thái 2D: $w^*_{\text{morph}} = \arg\max_w \text{Mean}_{q} \text{nDCG@10}(q; w)$.
2. **Oracle Per-Query ($w^{\text{oracle}}_q$):**
   - Với từng truy vấn $q$, chọn trọng số tối ưu hậu nghiệm riêng cho truy vấn đó (tách biệt theo từng trục):
     - $\text{Oracle-Sem}(q) = \max_{w \in \{0.0, \dots, 1.0\}} \text{AP}(q; w)$.
     - $\text{Oracle-Morph}(q) = \max_{w \in \{0.0, \dots, 1.0\}} \text{nDCG@10}(q; w)$.
   - **Cảnh báo diễn giải:** Oracle sử dụng thông tin nhãn/GT mask của chính truy vấn $q$, do đó chỉ đại diện cho **trần lý thuyết không thể đạt tuyệt đối** (upper bound), KHÔNG phải một phương pháp suy luận hợp lệ.

---

## 4. Phân tích Thống kê & Điều kiện Chuyển bước (Go/No-Go cho Adaptive Gating)

- **Kiểm định Paired Cluster Bootstrap theo PID:** Resample `34` PID có hoàn lại (`B = 10.000`, `seed = 20261220`) để ước lượng khoảng tin cậy 95% cho:
  - $\Delta_{\text{Fixed vs Global}} = \text{Metric}(w^*_{\text{fixed}}) - \text{Metric}(w = 0.0)$.
  - $\Delta_{\text{Oracle vs Fixed}} = \text{Metric}(\text{Oracle}) - \text{Metric}(w^*_{\text{fixed}})$ (*Headroom* cho Adaptive Gating).
- **Phân tích mối liên hệ với tín hiệu chất lượng phân đoạn (chỉ mang tính khám phá trên Validation):**
  - Kiểm tra tương quan giữa $w^{\text{oracle}}_q$ với các đặc trưng không dùng nhãn (`mask_area_ratio`, `mean_foreground_prob`, `prediction_entropy`, `connected_component_count`, `empty_mask_flag`) đã xuất sẵn bởi `train/predict_seg.py`.
- **Ràng buộc chống Stacking Leakage:**
  - Nếu Oracle Study cho thấy headroom đáng kể và được phê duyệt đi tiếp, bước tiếp theo bắt buộc chạy **5-fold OOF segmentation** trên `fold5` để tạo dự đoán sạch cho tập Train trước khi huấn luyện bất kỳ Quality Estimator / Adaptive Gating nào.
  - Tuyệt đối không dùng `train_predictions_insample.csv` để tuyên bố đã kiểm soát stacking leakage.

## Điều kiện bàn giao 4.5.1

Giữ đủ 2.151 gallery Train và 458 query Validation, kể cả mask rỗng hoặc diện tích dưới `cbir.roi.min_area_ratio`. Lưu cờ và lý do theo ID cho cả hai phía. Với query không hợp lệ, dùng thứ hạng Global cho toàn query. Với gallery không hợp lệ, giữ ảnh trong gallery và dùng vector Global đã chuẩn hóa cho ảnh đó ở nhánh embedding. Với nhánh descriptor, dùng thứ hạng Global của các gallery này làm vị trí dự phòng, điền các vị trí còn lại theo thứ hạng descriptor trên gallery hợp lệ. Chốt quy tắc trước khi chạy và báo số fallback theo split.

Đối chiếu SHA checkpoint segmentation, threshold, fingerprint preprocessing, checksum mask/probability, checkpoint encoder và danh sách ID theo đúng thứ tự của từng cache Global/ROI. Đối chiếu R0 với baseline Global cũ. Dùng nhãn query và GT mask cho scorer hoặc giám sát được phép. Truy xuất thực tế dùng toàn bộ gallery; within-class chỉ tồn tại ở scorer Morphology khóa 4.4.2.1-v1. Chỉ huấn luyện Gating sau Oracle Go/No-Go và sau khi có Train OOF hợp lệ.


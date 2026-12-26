# Thiết kế Nghiên cứu Oracle Study v2: Fixed Fusion vs. Gated Fusion (Nested PID-CV)

> **Trạng thái:** TÀI LIỆU THIẾT KẾ — CHƯA TRIỂN KHAI, CHƯA HUẤN LUYỆN ADAPTIVE GATING. Phiên bản v2 (2026-12-26) thay thế tiêu chí Go/No-Go v1 do lỗi logic (xem mục 0).
> **Điều kiện tiên quyết:** Chỉ chạy sau khi chốt encoder chính thức và hoàn tất bốn nhánh ROI Retrieval trên Official Validation (`458` ảnh / `34` PID). Tập **Test đóng đối với Retrieval và Segmentation**.

---

## 0. Đính chính so với phiên bản v1

Phiên bản v1 dùng $\Delta_{\text{Oracle}-\text{Fixed}}$ có CI 95% theo PID làm căn cứ Go/No-Go. Tiêu chí này **sai logic**: lưới của Oracle chứa cả $w^*_{\text{fixed}}$ nên $\text{Oracle}(q) \ge M(q; w^*_{\text{fixed}})$ với mọi $q$, do đó hiệu luôn $\ge 0$ và CI thường dương dù chênh lệch chỉ là nhiễu chọn-tối-đa. **$\Delta_{\text{Oracle}-\text{Fixed}}$ chỉ được báo cáo như trần mô tả, không bao giờ là tiêu chí quyết định.** Căn cứ quyết định là hiệu năng **ngoài mẫu (held-out PID)** của một bộ chọn $w$ học được từ đặc trưng không dùng nhãn.

## 1. Ký hiệu và lưới trọng số (thống nhất toàn dự án)

$$S(q,g;w)=(1-w)\,S_{\text{global}}(q,g)+w\,S_{\text{roi}}(q,g),\qquad w\in\{0.0,0.1,\dots,1.0\}\ (11\text{ mức})$$

- $w$ là **trọng số ROI**. Trọng số Global của Phương án C trong rules/TASKS là $\alpha=1-w$.
- Các khoảng cũ `alpha_range: [0.3, 0.7]` (`configs/default.yaml`) và `[0.1, 0.9]` (`TASKS.md`) **không dùng** cho nghiên cứu này; luôn quét toàn lưới $[0,1]$ và báo cáo nếu tối ưu nằm ở biên.
- $S_{\text{global}}$, $S_{\text{roi}}$ là cosine của vector đã chuẩn hóa $L_2$; ROI lấy từ nhánh ROI tốt nhất đã chọn trên Validation **trước** Oracle Study (kèm quy tắc fallback ở mục 6).
- Với mỗi query $q$ và mỗi $w$, tính trước đường cong $M(q;w)$ cho hai trục tách biệt: $\text{AP}(q;w)$ (semantic) và $\text{nDCG@10}(q;w)$ (morphology, bộ chấm khóa `4.4.2.1-v1`, GT mask chỉ dùng ở bộ chấm).

## 2. Các đại lượng

| Ký hiệu | Định nghĩa | Vai trò |
|---|---|---|
| $\text{Global}$ | $M(q;0)$ | Baseline (R0) |
| $\text{Fixed}_{CV}$ | $M(q;\hat w_{\text{fixed}})$ với $\hat w_{\text{fixed}}$ chọn **chỉ trên PID huấn luyện** của fold | Đối chứng nghiêm ngặt |
| $\text{Gated}_{CV}$ | $M(q;\hat w_q)$ với $\hat w_q$ dự đoán bởi mô hình học trên PID huấn luyện của fold | **Đối tượng quyết định** |
| $\text{Oracle}$ | $\max_w M(q;w)$ | Chỉ là trần mô tả, thiên lệch dương |

Cấm chọn $w^*_{\text{fixed}}$ trên toàn 34 PID rồi so với Gated (rò rỉ lựa chọn).

## 3. Quy trình Nested PID Cross-Validation

Đơn vị lấy mẫu là **PID** (34 PID Validation); mọi lát của một PID luôn ở cùng một phía.

1. **Vòng ngoài:** leave-one-PID-out (34 fold). Với fold $k$: PID giữ lại $=P_k$; PID huấn luyện $=$ 33 PID còn lại.
2. **Trong fold huấn luyện (không nhìn $P_k$):**
   - $\hat w_{\text{fixed}}^{(k)}=\arg\max_w$ trung bình query-weighted của $M(q;w)$ trên 33 PID (riêng cho từng trục; hòa → $w$ nhỏ hơn).
   - Mô hình $\hat w_q$: ridge hồi quy đa đầu ra $\hat M(q;w)=\beta_w^\top x_q$ cho 11 giá trị $w$, $x_q$ = đặc trưng **không dùng nhãn** đã xuất bởi `predict_seg.py` (`mask_area_ratio`, `mean_foreground_prob`, `prediction_entropy`, `connected_component_count`, `empty_mask_flag`, `fallback_flag`), chuẩn hóa z-score bằng thống kê của PID huấn luyện; hệ số phạt ridge chọn bằng leave-one-PID-out **bên trong** 33 PID từ $\{0.1,1,10,100\}$. Quy tắc chọn: $\hat w_q=\arg\max_w \hat M(q;w)$, hòa → gần $\hat w_{\text{fixed}}^{(k)}$ nhất.
   - Hai mô hình (fixed, gated) và siêu tham số được cố định **trước** khi đánh giá $P_k$; không thêm/bớt đặc trưng sau khi thấy kết quả.
3. **Đánh giá:** áp dụng lên các query của $P_k$, lưu $M(q;\hat w_{\text{fixed}}^{(k)})$, $M(q;\hat w_q)$, $M(q;0)$. Ghép 34 fold → dự đoán out-of-fold cho 458 query.
4. **Phân tích:** paired cluster bootstrap theo PID trên các giá trị out-of-fold đã sinh (B = 10.000, seed = 20261220; resample PID, giữ nguyên toàn bộ lát). Không fit lại mô hình trong bootstrap; ghi rõ đây là CI cho hiệu năng của quy trình đã chốt và chưa phản ánh phương sai khi chọn lại mô hình.
5. Báo cáo **cả hai estimand**: query-weighted (theo ảnh) và patient-weighted (trung bình đều theo PID).
6. Chẩn đoán dự đoán được hay không: tương quan Spearman out-of-fold giữa $\hat w_q$ và $w^{\text{oracle}}_q$ (tính theo PID bootstrap), cộng $R^2$ out-of-fold của $\hat M(q;w)$ so với dự đoán hằng số.

## 4. Δ_min (đặt trước, bất biến)

Chốt ngày **2026-12-26**, trước khi có bất kỳ kết quả ROI/fusion nào. Đổi sau khi nhìn kết quả phải mở phiên bản mới của tài liệu và ghi lý do.

| Trục | Endpoint chính | $\Delta_{\min}$ | Cơ sở chọn |
|---|---|---|---|
| Morphology | $\Delta_{\text{gate}}^{\text{morph}}=\text{nDCG@10}(\text{Gated}_{CV})-\text{nDCG@10}(\text{Fixed}_{CV})$ | **+0,010** | Cùng bậc với chênh lệch nhỏ nhất giữa các encoder mà CI loại trừ 0 ở Stage 4.3–4.4 (D1 − ConvNeXt V1: +0,0125 [0,0026; 0,0232]); nhỏ hơn mức này không đủ biện minh cho độ phức tạp + 5-fold OOF segmentation |
| Semantic | $\Delta_{\text{gate}}^{\text{sem}}=\text{mAP}(\text{Gated}_{CV})-\text{mAP}(\text{Fixed}_{CV})$ | không yêu cầu cải thiện; **non-inferiority −0,002** | mAP Validation đã ở trần (~0,997–0,999) nên không còn dư địa; chỉ yêu cầu Gating không làm hỏng |

## 5. Tiêu chí Go / No-Go cho Adaptive Gating (tất cả phải thỏa)

1. $\Delta_{\text{gate}}^{\text{morph}}\ge+0{,}010$ (ước lượng điểm) **và** cận dưới CI 95% PID-bootstrap $>0$, ở **cả** estimand query-weighted và patient-weighted.
2. Cận dưới CI 95% của $\Delta_{\text{gate}}^{\text{sem}}\ge-0{,}002$.
3. $\text{Gated}_{CV}$ không thua $\text{Global}$ (R0) có ý nghĩa: cận trên CI của $\text{Global}-\text{Gated}_{CV}$ không lớn hơn 0 ở trục semantic.
4. Kiểm tra độ nhạy: kết quả giữ dấu khi bỏ riêng PID có nhiều ca lỗi nhất (leave-worst-PID-out).

Nếu không đạt: **No-Go** cho Adaptive Gating và 5-fold OOF segmentation; giữ Fixed Fusion (hoặc R0 nếu Fixed không vượt Global). $\Delta_{\text{Oracle}-\text{Fixed}}$ chỉ được trình bày trong bảng mô tả, kèm cảnh báo thiên lệch dương.

Nếu đạt: bước tiếp theo bắt buộc là **5-fold OOF segmentation** theo `fold5` để tạo dự đoán Train sạch trước khi huấn luyện bất kỳ Quality Estimator/Gating nào; tuyệt đối không dùng `train_predictions_insample.csv` cho mục đích này.

## 6. Điều kiện bàn giao 4.5.1

Giữ đủ 2.151 gallery Train và 458 query Validation, kể cả mask rỗng hoặc diện tích dưới `cbir.roi.min_area_ratio`. Lưu cờ và lý do theo ID cho cả hai phía. Với query không hợp lệ, dùng thứ hạng Global cho toàn query. Với gallery không hợp lệ, giữ ảnh trong gallery và dùng vector Global đã chuẩn hóa cho ảnh đó ở nhánh embedding. Với nhánh descriptor, dùng thứ hạng Global của các gallery này làm vị trí dự phòng, điền các vị trí còn lại theo thứ hạng descriptor trên gallery hợp lệ. Chốt quy tắc trước khi chạy và báo số fallback theo split.

Đối chiếu SHA checkpoint segmentation, threshold, fingerprint preprocessing, checksum mask/probability, checkpoint encoder và danh sách ID theo đúng thứ tự của từng cache Global/ROI. Đối chiếu R0 với baseline Global cũ. Dùng nhãn query và GT mask cho scorer hoặc giám sát được phép. Truy xuất thực tế dùng toàn bộ gallery; within-class chỉ tồn tại ở scorer Morphology khóa 4.4.2.1-v1. Chỉ huấn luyện Gating sau Oracle Go/No-Go và sau khi có Train OOF hợp lệ.

## 7. Giới hạn đã biết

- Cả 34 PID Validation đã được dùng cho: chọn checkpoint, ngưỡng segmentation 0,35, so sánh encoder và nay là chọn fusion. Kết quả Oracle/Gating là **bằng chứng phát triển**, có lạc quan do dùng lặp; không phải ước lượng độc lập. Chỉ Test (khi được mở, một lần, sau khi đóng băng cấu hình) mới cho ước lượng không thiên lệch.
- Tập Test chưa mở cho Retrieval và Segmentation; **đã** mở cho Classification (Giai đoạn 2) và Grad-CAM++ (3.1, kể cả việc sửa CAM sau khi quan sát Test). Không được tuyên bố Test "hoàn toàn sạch".
- Mô hình ridge trên 34 PID có phương sai lớn; kết quả No-Go có thể do thiếu công suất thống kê chứ không chứng minh Gating vô ích. Báo cáo kích thước hiệu ứng cùng CI, không chỉ dấu hiệu Go/No-Go.

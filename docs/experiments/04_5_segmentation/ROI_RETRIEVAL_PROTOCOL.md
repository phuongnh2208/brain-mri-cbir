# Thiết kế Giao thức Thực nghiệm ROI Retrieval (Nhiệm vụ 4.2)

> **Trạng thái:** TÀI LIỆU THIẾT KẾ (CHƯA CHẠY HÀNG LOẠT ROI RETRIEVAL KHI CHƯA DUYỆT ENCODER CUỐI CÙNG).
> **Nguyên tắc chống rò rỉ:** Predicted mask chỉ dùng cho truy xuất (retrieval); Ground-truth (GT) mask chỉ dùng làm bộ chấm hình thái (`4.4.2.1-v1`) hoặc tín hiệu giám sát huấn luyện. Tập **Test đóng đối với Retrieval và Segmentation** (đã mở cho Classification và Grad-CAM++).

---

## 1. Dữ liệu Đầu vào & Kiểm soát Rò rỉ

- **Tập đánh giá phát triển:** Figshare `Gallery = Train` (`2.151` ảnh / `162` PID) và `Query = Official Validation` (`458` ảnh / `34` PID).
- **Nguồn mask dự đoán:** Xuất từ `train/predict_seg.py` (`outputs/thesis_experiments/04_5_segmentation/resnet50_unet/predictions/`) ở hệ tọa độ ảnh gốc `512×512` (cùng `checkpoint_sha256` và ngưỡng `τ` đã chọn trên Validation).
- **Cảnh báo In-Sample (Bắt buộc):**
  - Dự đoán của tập `Train` từ checkpoint `resnet50_unet` huấn luyện trên chính tập `Train` được gắn cờ `in_sample = True` (`train_predictions_insample.csv`).
  - Đối với bước so sánh ROI Retrieval thuần túy (không học tham số từ dự đoán Train), cần ghi nhận rõ nguy cơ chênh lệch chất lượng mask giữa Gallery (`Train in-sample`) và Query (`Validation out-of-sample`).
  - Khi tiến tới huấn luyện Quality Estimator hoặc Adaptive Gating (sau khi duyệt Oracle Study), **bắt buộc** dùng dự đoán **5-fold Out-of-Fold (OOF)** theo `fold5` (không dùng dự đoán `in_sample`).

---

## 2. Bốn Nhánh So sánh (ROI Ablation Protocol)

Mọi nhánh dùng chung một encoder đã chốt (khi được duyệt), chung tập `Gallery = Train` / `Query = Validation`, chuẩn hóa vector $L_2$ và chỉ mục `FAISS IndexFlatIP` trên CPU:

| Nhánh | Tên gọi | Đầu vào Encoder / Vector truy xuất | Cơ chế Fallback khi mask rỗng / diện tích `< 0.1%` |
| :---: | :--- | :--- | :--- |
| **R0** | **Global-only** | Ảnh MRI toàn khung gốc `512×512` → resize `224×224` (Phương án A chuẩn). | Không áp dụng. |
| **R1** | **Masked ROI** | Ảnh MRI `512×512` nhân theo pixel với **predicted binary mask** (nền ngoài vùng u đặt về `0`) → resize `224×224`. | Fallback về vector **Global-only (R0)** và ghi log `fallback_flag = True`. |
| **R2** | **Cropped ROI (+20% margin)** | Khung bao vuông quanh **predicted binary mask** trên ảnh gốc `512×512`, nới rộng biên **`+20%`** (khảo sát thêm `0% / 15% / 25%` trên Validation), cắt và resize một lần duy nhất về `224×224`. | Fallback về vector **Global-only (R0)** và ghi log `fallback_flag = True`. |
| **R3** | **Mask Descriptor-only** | Vector đặc trưng hình học 2D trích xuất trực tiếp từ **predicted binary mask** bằng `cbir/morphology_features.py` (chuẩn hóa robust **median/IQR** (IQR = Q75 − Q25, đúng như `cbir/morphology_relevance.py`) khớp riêng trên tập Train, khoảng cách $L_1$ âm hoặc cosine chuẩn hóa; **không** có đặc trưng vị trí/centroid vì protocol `4.4.2.1-v1` đã loại). **Lưu ý cấu trúc:** R3 dùng cùng họ đặc trưng hình học với bộ chấm hình thái nên có lợi thế cấu trúc; kết quả R3 là *tham chiếu căn chỉnh đặc trưng*, trình bày ở hàng riêng và **không** dùng để tuyên bố R3 "tốt hơn" các nhánh embedding hay để chọn nhánh ROI cho Oracle Study. | Fallback về khoảng cách cực đại / thứ hạng Global-only và ghi nhận tỷ lệ fallback. |

---

## 3. Tiêu chí Đánh giá & Tái sử dụng Module Hiện có

- **Tách bạch hai trục đánh giá (theo protocol khóa `4.4.2.1-v1`):**
  1. **Trục Ngữ nghĩa (Semantic Retrieval — `cbir/metrics_cbir.py`):** `P@1`, `P@5`, `P@10`, `mAP`, `Macro-mAP`, `Patient-diverse mAP`.
  2. **Trục Hình thái 2D (Morphological Retrieval — `cbir/evaluate_morphology_modern.py` & `cbir/check_morphology_modern.py`):** `nDCG@5`, `nDCG@10`, `Patient-diverse nDCG@10`, `Distance@5`, `Distance@10`, `delta_random` — chấm hoàn toàn bằng **GT mask** (không thay đổi bộ chấm đã khóa).
- **Kiểm định thống kê:** Paired cluster bootstrap 95% CI theo `34` PID (`B = 10.000`, `seed = 20261220`) cho từng cặp nhánh (`R1/R2/R3` vs `R0`), kèm báo cáo tỷ lệ fallback (`empty_mask_flag` hoặc `mask_area_ratio < 0.001`) và phân tích độ nhạy theo kích thước u (`train_area_quartile`).

## Điều kiện bàn giao 4.5.1

Giữ đủ 2.151 gallery Train và 458 query Validation, kể cả mask rỗng hoặc diện tích dưới `cbir.roi.min_area_ratio`. Lưu cờ và lý do theo ID cho cả hai phía. Với query không hợp lệ, dùng thứ hạng Global cho toàn query. Với gallery không hợp lệ, giữ ảnh trong gallery và dùng vector Global đã chuẩn hóa cho ảnh đó ở nhánh embedding. Với nhánh descriptor, dùng thứ hạng Global của các gallery này làm vị trí dự phòng, điền các vị trí còn lại theo thứ hạng descriptor trên gallery hợp lệ. Chốt quy tắc trước khi chạy và báo số fallback theo split.

## Điều kiện bổ sung (rà soát 2026-12-26)

- **Kết luận so sánh:** mọi so sánh nhánh dùng paired cluster bootstrap theo PID; chỉ gọi là vượt trội khi CI 95% loại trừ 0, và báo cáo `morph_delta_random` (nDCG@10 trừ baseline ngẫu nhiên cùng tập) cạnh `nDCG@10` trong bảng chính.
- **Ký hiệu fusion:** dùng $w$ (trọng số ROI), $\alpha=1-w$; lưới $\{0,0.1,\dots,1\}$ như `ORACLE_FUSION_STUDY_DESIGN.md`; không dùng các khoảng cũ `[0.3,0.7]`/`[0.1,0.9]`.
- **Trạng thái Test:** chưa mở cho Retrieval/Segmentation; đã mở cho Classification và Grad-CAM++. Validation (34 PID) đã dùng nhiều lần nên mọi kết quả ở đây là bằng chứng phát triển.

Đối chiếu SHA checkpoint segmentation, threshold, fingerprint preprocessing, checksum mask/probability, checkpoint encoder và danh sách ID theo đúng thứ tự của từng cache Global/ROI. Đối chiếu R0 với baseline Global cũ. Dùng nhãn query và GT mask cho scorer hoặc giám sát được phép. Truy xuất thực tế dùng toàn bộ gallery; within-class chỉ tồn tại ở scorer Morphology khóa 4.4.2.1-v1. Chỉ huấn luyện Gating sau Oracle Go/No-Go và sau khi có Train OOF hợp lệ.


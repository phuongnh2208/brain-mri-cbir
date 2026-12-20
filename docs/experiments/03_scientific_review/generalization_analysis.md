# Phân tích khả năng tổng quát hóa (Cập nhật Giai đoạn 3.1)

Nguồn: `02_classification/predictions/*_{val,test}.csv`, `outputs/cls/<run>/history.csv`. Script: [stage3_patient_stats.py](../../../train/stage3_patient_stats.py) (chỉ đọc CSV, không train, không đổi model/split). Kết quả máy: `stats_summary.json`, `overall_metric_views.csv`, `patient_sensitivity.csv`, `paired_bootstrap_results.csv`.

## 1. Kiểm tra độc lập

| Hạng mục | Bằng chứng | Kết luận |
|---|---|---|
| Checkpoint selection | `argmax(val_macro_f1)` trong history = best_epoch (27/29/4); Macro-F1 tính lại từ `*_val.csv` khớp 4 chữ số (0.9926/0.9921/0.9977). Không có cột Test trong history. | Đúng, chọn thuần bằng Val. |
| Tính nhất quán CSV/metric | Đã kiểm tra bằng assert trên cả Val & Test: `image_id` duy nhất và đồng nhất 3 model; `patient_id` đồng nhất; `gt_id` và `ground_truth` đồng nhất; class mapping (`0: glioma, 1: meningioma, 2: pituitary`) khớp cả GT lẫn prediction; xác suất hữu hạn, nằm trong `[0,1]`, tổng ≈ 1 (`atol=1e-4`); `argmax(p) == pred_id` 100%. | Toàn bộ assert PASS; không có lỗi metric. |
| Preprocessing | Val & Test dùng chung `eval_tf` (đã xác nhận GĐ2); Grad-CAM dùng cùng `get_transforms(is_train=False)`. | Nhất quán. |
| Data leakage | 0 PID trùng giữa train/val/test (audit GĐ1); `fig_103673` chỉ có ở Test (18/18 lát); `.mat` PID khớp manifest. | Không có dấu hiệu leak. |
| Overfitting & Validation bias | Val 34 PID gần bão hòa (1–3 lỗi/458). Swin chọn epoch 4 (trong warmup) và **chỉ 1 epoch** nằm trong 0.5 điểm của best → nhạy nhiễu; ConvNeXt có 15 epoch trong 0.5 điểm (plateau ổn định). | Val bão hòa làm giảm khả năng phân biệt checkpoint. |
| Patient-level shift | Test (37 PID) có các ca dị biệt mà cả ba mô hình sai hoàn toàn (`fig_103673`, u màng não nhỏ vùng đường giữa — xem `patient_103673_analysis.md`). 5-fold CV ResNet-50 (Tuần 3): Macro-F1 `91.95 ± 4.15%` — Test `88.54%` nằm trong biên dao động giữa các fold. | Phương sai mức bệnh nhân là yếu tố chính, phù hợp với phương sai giữa fold. |

## 2. Các góc nhìn metric (Test chính thức, không loại PID)

| Mô hình | Img Acc | Img Macro-F1 | PID-balanced Acc | PID-balanced Macro-F1 | Patient-level Acc (37 PID) | Patient-level Macro-F1 | PID sai |
|---|---|---|---|---|---|---|---|
| ResNet-50 | 89.89 | 88.54 | 89.88 | 90.01 | 89.19 | 89.58 | 4 |
| ConvNeXt-Tiny | 92.09 | 90.96 | 92.82 | 92.64 | 94.59 | 94.18 | 2 |
| Swin-Tiny | 89.89 | 88.39 | 89.14 | 89.13 | 91.89 | 92.03 | 3 |

- PID-balanced: trọng số ảnh = `1 / số lát của PID`. Patient-level: trung bình xác suất các lát → argmax; hợp lệ vì mỗi PID có đúng 1 nhãn (đã assert).
- Patient-level chỉ có 37 đơn vị (mỗi PID ≈ 2.7 điểm %), không dùng thay thế metric chính thức.

## 3. Phân tích độ nhạy Leave-One-Patient-Out (không loại PID khỏi Test chính thức)

Tính tỷ lệ thu hẹp khoảng cách Validation–Test khi tạm loại riêng `fig_103673` bằng số liệu đầy đủ chưa làm tròn:
$$R = \frac{F1_{\text{without\_103673}} - F1_{\text{test}}}{F1_{\text{val}} - F1_{\text{test}}}$$

| Mô hình | $F1_{\text{val}}$ | $F1_{\text{test}}$ | $F1_{\text{without\_103673}}$ | Gap Val–Test | $\Delta F1$ khi bỏ `fig_103673` | Tỷ lệ $R$ (chưa làm tròn) |
|---|---|---|---|---|---|---|
| ResNet-50 | 0.992572 | 0.885352 | 0.930546 | 0.107220 | +0.045195 | **42.15%** |
| ConvNeXt-Tiny | 0.992135 | 0.909647 | 0.958355 | 0.082488 | +0.048708 | **59.05%** |
| Swin-Tiny | 0.997654 | 0.883900 | 0.930608 | 0.113755 | +0.046708 | **41.06%** |

*(Ghi chú: nếu tính từ số làm tròn 4 chữ số, $R$ tương ứng là 42.07%, 59.15% và 41.04%.)*

- **Lưu ý diễn giải:** Tỷ lệ $R$ khác biệt đáng kể giữa các mô hình — đặc biệt cao ở **ConvNeXt-Tiny (59.05%)** do tổng số lỗi trên Test của ConvNeXt thấp hơn (36 lỗi, trong đó `fig_103673` chiếm đúng 18/36 = 50% tổng lỗi), trong khi ở ResNet-50 (42.15%) và Swin-Tiny (41.06%) gần mức ~41–42%. Không gộp chung cả ba mô hình vào khoảng 40–45%, và **không diễn giải $R$ là quan hệ nhân quả**; đây chỉ là thước đo độ nhạy của ước lượng điểm khi một bệnh nhân có 18 lát cắt sai hoàn toàn ảnh hưởng mạnh đến tập Test quy mô 37 PID.
- Khoảng Macro-F1 qua 37 lần LOPO: ResNet `[87.06%, 93.05%]`, ConvNeXt `[89.99%, 95.84%]`, Swin `[86.88%, 93.06%]`.
- Thứ hạng LOPO: ConvNeXt đứng đầu trong **37/37** lần; ResNet vs Swin đổi chỗ (31 lần ResNet > Swin, 6 lần ngược lại).
- Các PID ảnh hưởng lớn tiếp theo: `fig_102648` (pituitary, ConvNeXt sai 10/17), `fig_112002` (meningioma, sai 9/5/9).

## 4. Paired cluster bootstrap (Nhiệm vụ 4)

Lấy mẫu lại 37 PID có hoàn lại, `B = 10.000`, `seed = 20261220` (`numpy.default_rng`); cùng tập PID cho hai mô hình trong mỗi lần lặp. Lớp vắng: giữ mẫu, F1 tính trên cả 3 nhãn với `zero_division=0` (thực tế `0/10.000` mẫu thiếu lớp). CI percentile 2.5–97.5 của *chênh lệch*.

| A − B | ΔAcc (CI 95%) | ΔMacro-F1 (CI 95%) | p bootstrap (F1) |
|---|---|---|---|
| ConvNeXt − ResNet | +2.20 [−2.94, +7.23] | +2.43 [−2.56, +7.85] | 0.3066 |
| ConvNeXt − Swin | +2.20 [−1.85, +6.32] | +2.57 [−1.38, +7.06] | 0.1924 |
| ResNet − Swin | 0.00 [−2.67, +2.63] | +0.15 [−2.96, +3.00] | 0.9268 |

→ ConvNeXt nhất quán cao hơn về ước lượng điểm và thứ hạng LOPO, nhưng **không có cặp nào đạt ý nghĩa thống kê ở mức 5%** với 37 bệnh nhân. Trong khóa luận chỉ nên viết "có xu hướng tốt hơn", không kết luận "tốt hơn có ý nghĩa thống kê".

## 5. Kết luận

1. Không phát hiện lỗi implementation, data leakage hay sai lệch metric/preprocessing.
2. Khoảng cách Val–Test phản ánh sự kết hợp giữa **phương sai mức bệnh nhân** trên tập Test nhỏ (37 PID, sai số tập trung cao ở vài bệnh nhân) và **hiện tượng bão hòa Val** (làm giảm độ phân giải khi chọn checkpoint, đặc biệt Swin ở epoch 4).
3. Báo cáo chính thức vẫn sử dụng toàn bộ 455 ảnh / 37 PID Test; LOPO và patient-level chỉ báo cáo kèm như phân tích độ nhạy.

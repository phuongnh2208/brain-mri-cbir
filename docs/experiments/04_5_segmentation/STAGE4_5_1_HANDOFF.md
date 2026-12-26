# Stage 4.5.1 — Bàn giao bộ dự đoán

**Nguồn dữ liệu** là `outputs/thesis_experiments/04_5_segmentation/resnet50_unet/predictions/`. Dùng `train_predictions_insample.csv` cho gallery và `val_predictions.csv` cho query. Bằng chứng kiểm toán nằm ở thư mục ngang hàng `4.5.1-integrity-v1/`; `gate_decision.json` ghi kết quả nghiệm thu.

| Hạng mục | Train | Validation |
|---|---:|---:|
| Ảnh / PID | 2.151 / 162 | 458 / 34 |
| in_sample | True | False |
| Mask rỗng | 28 | 13 |
| Mask có foreground nhưng diện tích <0,1% | 10 | 5 |
| Tổng ảnh cần fallback theo quy tắc hiện hành | 38 | 18 |

**Kiểm tra trước khi đọc ROI.** So manifest SHA-256 và checkpoint SHA-256 với `checkpoint_replay.json`. So danh sách image_id, PID, split và thứ tự với `prediction_alignment.csv`; so SHA-256 của từng PNG với `artifact_integrity.csv`. Mask nhị phân uint8 0/255 đã ở hệ tọa độ MRI; đọc probability nguyên bit-depth uint16, chia 65535. Giữ binary mask từ exporter ở ngưỡng 0,35 khi cần quyết định foreground sát ngưỡng. Dùng kích thước thực trong metadata cho từng ảnh. Sau khi kết xuất cache encoder, cần kiểm tra cả SHA encoder và thứ tự ID ở từng nhánh.

**Giới hạn sử dụng.** Giữ tất cả ảnh ở cả gallery và query, ghi nhận fallback theo hai phía. Train là in-sample với segmenter hiện tại, chỉ dùng cho gallery ở bước so sánh retrieval. Muốn học quality estimator/gating cần Train OOF sau Oracle Go/No-Go. Nhãn query và GT chỉ được dùng theo quy tắc chấm điểm/giám sát trong hai tài liệu thiết kế. Việc duyệt kết quả Stage 4.5.1 và lựa chọn encoder cho thực nghiệm kế tiếp thuộc người phụ trách.

**Tài liệu đi kèm.** `STAGE4_5_1_FIX_REPORT.md` ghi metrics, CI, phân tích lỗi và căn cứ giữ checkpoint. `STAGE4_5_1_TEST_REPORT.md` ghi kiểm thử, độ chính xác đối chiếu và lệnh chạy lại. `ROI_RETRIEVAL_PROTOCOL.md` và `ORACLE_FUSION_STUDY_DESIGN.md` là các bản thiết kế dùng để xét duyệt bước sau.


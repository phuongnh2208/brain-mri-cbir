# Rà soát trước sửa tại 5b2d68c

| Mức | Quan sát và nguyên nhân |
|---|---|
| Critical | Chưa có bằng chứng trực tiếp rằng checkpoint hỏng. |
| High | Phép giao/union broadcast trước khi đếm, tái hiện Dice 1,5 và IoU 1 với (1,3)/(3,3). Vòng lặp theo số probability nhận 1/2 ảnh. So sánh NaN với ngưỡng cho cờ empty=True. |
| High | Dataset dùng >127 và trả mask rỗng nếu thiếu file. Loader kiểm tra giá trị bằng tập {0,1,255} nên chấp nhận encoding trộn. |
| High | Export đọc summary theo thư mục mặc định, cho ghi đè cache, không so SHA. Không ràng buộc đầu ra model với ID/PID. |
| Medium | Size thực lấy từ default config, CSV và latency ghi cứng 224. Snapshot cũ chỉ chứa cấu hình segmentation. Epoch validation có thể tính GT rỗng sau resize là Dice=1. |
| Medium | Gradient cuối epoch chia cố định cho accum_steps cả khi cửa sổ cuối thiếu microbatch. |
| Low | Seed/cấu hình không đủ để chứng minh bit-exact trên môi trường khác. |

Model trả một kênh logits, không activation. BCEWithLogits và Soft Dice ép FP32 ngoài autocast. Validation không augment, train biến đổi hình học đồng bộ qua Compose. Ảnh resize AREA, mask nearest; sigmoid trước bilinear về H,W gốc rồi mới threshold. HD95 gộp hai hướng, biên 8-neighbor. Chọn checkpoint theo Dice 224 tại 0,50; early stopping sau 10 epoch không tăng. Quét ngưỡng trên Validation ở tọa độ gốc. Cần kiểm tra độc lập lịch sử, PNG, identity và replay trước khi bàn giao.

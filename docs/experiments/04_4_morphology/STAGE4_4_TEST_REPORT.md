# Báo cáo kiểm thử 4.4.2.1

- Suite unittest trong tests/: 22/22 PASS, bao gồm 8 kiểm thử hồi quy integrity. Ba ca Grad-CAM++ dạng hàm chạy riêng bằng tests/test_xai_gradcampp.py: 3/3 PASS.
- Regression chạy trên output tạm tạo bằng embedding và mask tổng hợp, trước tiên xác nhận bộ dữ liệu nguyên vẹn PASS. Từng test dùng bản sao riêng. Checker đã từ chối khi sửa nDCG@10 của ResNet-50 thành 0.12345, sửa distance@10, sửa macro-nDCG trong summary, sửa gain trong top5, đảo metadata feature, thiếu encoder và chèn NaN sai vị trí. Kiểm thử lock từ chối phiên bản cấu hình khác dù file YAML và cấu hình trong bộ nhớ khớp nhau.
- Smoke Train CPU dùng đủ năm cache, 52 ảnh gallery và 6 query tách PID. Kiểm lại 12 biến thể, cả continuous/graded, image/patient-diverse, random và random_uniform_pid theo chế độ: 1.872 dòng per_query, 312 dòng summary và 150 vị trí minh họa PASS.
- Các script kiểm toán dữ liệu gốc ngoài tests/ có thể chọn ảnh trên toàn cohort nên không dùng trong chuỗi này. Không chạy Full Validation hoặc truy cập kết quả Test trong đợt sửa này. Smoke không đo hiệu quả encoder trên Validation.

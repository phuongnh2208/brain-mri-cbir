# Stage 4.5.1 — Báo cáo kiểm thử

Môi trường Python của repository (`.venv`), CUDA trên máy thực nghiệm. Báo cáo JSON và log ở thư mục audit riêng. Hai log `full.txt` và `full_with_replay.txt` giữ nguyên kết quả trung gian; log nghiệm thu là `acceptance.txt`.

| Bộ kiểm thử | Kết quả |
|---|---:|
| Segmentation baseline | 7/7 |
| Segmentation integrity | 12/12, gồm các subtest và đối chứng âm |
| DINOv3 HPO | 6/6 |
| Modern ConvNeXt | 6/6 |
| Morphology | 6/6 |
| Morphology integrity | 8/8 |
| CBIR Global | 8/8 |
| Dataset (script) | 4/4 nhóm |
| GPU smoke | CUDA, 44 ảnh train nội bộ / 12 PID và 18 ảnh validation nội bộ / 6 PID, tất cả thuộc official Train |
| Smoke artifact checker | 12 cặp dự đoán, 6 Validation, 3.145.728 pixel |

Smoke sau khi đặt seed augmentation cho hai epoch có loss 1,951452 rồi 1,857432. VRAM đỉnh 1,0024 GB trên trần 5,4 GB; checkpoint reload sai khác lớn nhất 0. Trong lần chạy đầu, thư viện thử kiểm tra Hugging Face, dùng được trọng số có sẵn cục bộ. Lần chạy smoke cuối đặt `HF_HUB_OFFLINE=1`.

## Negative controls

| Điều kiện | Bằng chứng trong test_segmentation_integrity |
|---|---|
| 01–03 | Cả Dice/IoU và HD95 từ chối (1,3)/(3,3) và mask 3D. |
| 04–07 | Encoding trộn, giá trị 2, NaN, Inf, số âm, probability >1 và threshold lỗi đều bị từ chối. |
| 08–10 | Thiếu prediction, tập rỗng, ID rỗng/trùng, hoán vị slice, thay PID bị phát hiện. |
| 11–12 | Bool, PNG 0/1 và 0/255 Unicode cho kết quả đúng; thiếu GT khi MRI vẫn tồn tại gây FileNotFoundError ở Dataset. |
| 13 | Hình chữ nhật lệch tâm qua resize về H,W gốc, kiểm tra trọng tâm, bốn biên và Dice. |
| 14–16 | Từ chối uint8, đếm riêng pixel khác ngoài/trong giới hạn lượng tử hóa. |
| 17–19 | Đổi nội dung checkpoint, ngưỡng, config fingerprint; kiểm tra xuất cache hoàn chỉnh và chặn ghi đè qua CLI. |
| 20–21 | PID trùng giữa Train/Validation và yêu cầu mở Test gây lỗi trước khi đọc dữ liệu. |
| 22–24 | Sửa Dice/nhãn trong CSV tạm, sửa Patient Macro Dice trong summary tổng hợp, thay mask_area_ratio trong cache tạm. Checker smoke đi từ exit 0 sang exit 1, chỉ rõ slice2 và trường bị sửa. |

## Độ chính xác đối chiếu

- Pixel binary và số thành phần liên thông phải khớp chính xác. Khi so binary với PNG probability, chỉ cho phép pixel khác nếu khoảng cách tới threshold ≤ 0,5/65535. Ở ngưỡng 0,35 có 11 pixel trên 11 ảnh trong khoảng này, 0 pixel ngoài khoảng. Danh sách ID nằm ở các dòng `different > 0` trong `probability_mask_consistency.csv`.
- Binary mask đã lưu là căn cứ tính Dice, IoU, HD95 ở ngưỡng chọn. CSV full precision dùng sai số tuyệt đối 1e-12; summary/sweep 6 chữ số dùng nửa đơn vị ở chữ số cuối; HD95 summary 4 chữ số dùng 0,00005 px. Cờ và ID so sánh trực tiếp. Diện tích mask được làm tròn lại đúng 6 chữ số như exporter.
- Mean foreground probability có sai số lượng tử 0,5/65535, cộng nửa đơn vị làm tròn CSV và 2e-7 cho phép tính trung bình FP32. Với entropy tự nhiên, giới hạn thay đổi của entropy Bernoulli là H(0,5/65535) cộng nửa đơn vị làm tròn CSV.
- Kiểm tra sơ bộ bằng PNG đơn thuần ghi nhận 7 chênh lệch ở các thống kê của ngưỡng 0,40, 0,45 và 0,55. Lượng tử hóa làm mất thông tin phía nào của ngưỡng đối với một số pixel. Dùng lại float32 từ replay đã đối chiếu chính xác với cache để tính lưới cũ. Giữ số cũ, số tính lại và ID bị ảnh hưởng trong `png_only_crosscheck_differences.csv`, `checkpoint_replay_sweep.csv`, `sweep_quantization_images.csv`. Không mở rộng lưới.
- Dòng sơ bộ còn lại là `figshare_2565`: tỷ lệ đúng là 0,0546875, CSV ghi 0,054688. Phép trừ float64 hai giá trị ở đúng biên nửa đơn vị có thể vượt 5e-7 vì biểu diễn nhị phân. Checker cuối áp dụng đúng phép làm tròn 6 chữ số rồi yêu cầu bằng nhau, với tolerance bằng 0.

## Tái chạy

Từ root repository, dùng Python trong `.venv`. Chọn thư mục kết quả mới bên ngoài run gốc. Full mode tự replay checkpoint trước khi kiểm toán. Smoke mode chỉ đọc pixel của mẫu, đồng thời kiểm tra tập ID, PID và toàn bộ danh mục đường dẫn của cache.

```powershell
.\.venv\Scripts\python -m unittest discover -s tests -p 'test_segmentation*.py' -v
.\.venv\Scripts\python -m train.check_segmentation --mode smoke --out outputs/check_seg_smoke
.\.venv\Scripts\python -m train.check_segmentation --mode full --out outputs/check_seg_full
```


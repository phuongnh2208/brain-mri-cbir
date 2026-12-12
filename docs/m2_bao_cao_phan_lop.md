# M2 — Kết quả phân lớp u não trên Figshare

## Bảng A — So sánh mô hình

Seed 42. Tập test đã khóa gồm 455 lát cắt từ 37 PID. Checkpoint được chọn theo Macro-F1 validation.

SHA-256 của manifest dùng khi bàn giao là `202ce6468793a998d39d3a9401cb6ddef7000c5033cadf3e1ecf5457845314f2`.

| Mô hình | Tập | Epoch tốt nhất | Accuracy | Macro-P | Macro-R | Macro-F1 | Macro AUC | ECE | F1 glioma | F1 meningioma | F1 pituitary |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ResNet-50 | val | 27 | 0.9934 | 0.9923 | 0.9929 | 0.9926 | 0.9989 | 0.0920 | 0.9953 | 0.9860 | 0.9964 |
| ResNet-50 | test | 27 | 0.8989 | 0.8924 | 0.8864 | 0.8854 | 0.9383 | 0.0435 | 0.9395 | 0.8056 | 0.9110 |
| ConvNeXt-Tiny | val | 29 | 0.9934 | 0.9923 | 0.9921 | 0.9921 | 0.9967 | 0.0789 | 0.9977 | 0.9860 | 0.9927 |
| ConvNeXt-Tiny | test | 29 | 0.9209 | 0.9291 | 0.9009 | 0.9096 | 0.9498 | 0.0644 | 0.9606 | 0.8762 | 0.8922 |
| Swin-Tiny | val | 4 | 0.9978 | 0.9984 | 0.9969 | 0.9977 | 0.9999 | 0.0956 | 0.9977 | 0.9953 | 1.0000 |
| Swin-Tiny | test | 4 | 0.8989 | 0.9057 | 0.8796 | 0.8839 | 0.9341 | 0.0707 | 0.9412 | 0.8137 | 0.8968 |

[Bảng A dạng CSV](../outputs/cls/week4_cls_comparison.csv)

- ResNet-50 [ma trận nhầm lẫn và reliability diagram](../outputs/cls/resnet50_figshare_split_s42_main_20261206_161346/test_confusion_reliability.png), [chỉ số](../outputs/cls/resnet50_figshare_split_s42_main_20261206_161346/summary.json), [tái đánh giá](../outputs/cls/resnet50_figshare_split_s42_main_20261206_161346/reeval.json), [checkpoint](../outputs/cls/resnet50_figshare_split_s42_main_20261206_161346/best_model.pt).
- ConvNeXt-Tiny [ma trận nhầm lẫn và reliability diagram](../outputs/cls/convnext_tiny_figshare_split_s42_20261212_204319/test_confusion_reliability.png), [chỉ số](../outputs/cls/convnext_tiny_figshare_split_s42_20261212_204319/summary.json), [tái đánh giá](../outputs/cls/convnext_tiny_figshare_split_s42_20261212_204319/reeval.json), [checkpoint](../outputs/cls/convnext_tiny_figshare_split_s42_20261212_204319/best_model.pt).
- Swin-Tiny [ma trận nhầm lẫn và reliability diagram](../outputs/cls/swin_tiny_figshare_split_s42_20261212_210040/test_confusion_reliability.png), [chỉ số](../outputs/cls/swin_tiny_figshare_split_s42_20261212_210040/summary.json), [tái đánh giá](../outputs/cls/swin_tiny_figshare_split_s42_20261212_210040/reeval.json), [checkpoint](../outputs/cls/swin_tiny_figshare_split_s42_20261212_210040/best_model.pt).

ConvNeXt-Tiny được đánh giá lại từ checkpoint sau lỗi vẽ biểu đồ. Thời gian huấn luyện lấy từ tổng thời gian các epoch trong `history.csv`. Ô VRAM đỉnh để trống vì lượt chạy chưa ghi giá trị này.

## Đối chứng rò rỉ ResNet-50 trên train+val

Hai nhánh lấy 2609 lát cắt, 196 PID từ train+val và chia lại thành 1888/366/355 lát cắt cho train/val/test nội bộ. Chênh lệch là kết quả mô tả của hai phép chia lại trên cùng pool phát triển, với các tập kiểm tra nội bộ có thành phần ảnh khác nhau.

| Nhánh | Accuracy | Macro-F1 | ECE | PID giao train/test | Ảnh test trùng PID train |
| --- | --- | --- | --- | --- | --- |
| Theo PID | 0.9493 | 0.9291 | 0.0753 | 0 | 0.00% |
| Ngẫu nhiên theo lát cắt | 0.9690 | 0.9656 | 0.0906 | 148 | 99.72% |

Chênh lệch Macro-F1 của nhánh ngẫu nhiên so với nhánh chia theo PID là +3.65 điểm phần trăm.

[Chỉ số hai nhánh](../outputs/cls/devctrl_resnet50_s42_summary.json)

## Grad-CAM++

Bản đồ giải thích lớp đã lưu trong dự đoán test. Tỷ lệ điểm cực đại trong mask và tỷ lệ năng lượng trong mask được tính trên toàn bộ tập test đã khóa. Bản đồ rỗng được tính là trượt điểm cực đại và có năng lượng trong mask bằng 0. Tỷ lệ diện tích mask là mốc tham chiếu cho bản đồ phân bố đều.

Lớp mục tiêu là block cuối của `layer4` ở ResNet-50, stage cuối ở ConvNeXt-Tiny và `norm1` ngay trước attention của block cuối ở Swin-Tiny. Lưới chung hiển thị viền mask chuẩn trên ảnh tham chiếu.

| Mô hình | Số ảnh | Điểm cực đại trong mask | Năng lượng trong mask | Diện tích mask | Bản đồ rỗng |
| --- | --- | --- | --- | --- | --- |
| ResNet-50 | 455 | 15.16% | 8.51% | 1.67% | 0 |
| ConvNeXt-Tiny | 455 | 0.66% | 0.40% | 1.67% | 437 |
| Swin-Tiny | 455 | 6.59% | 3.10% | 1.67% | 24 |

Grad-CAM++ tại stage cuối của ConvNeXt-Tiny cho 437/455 bản đồ rỗng. Các ô này hiện ảnh xám gốc kèm nhãn ‘CAM rỗng’. Cột ‘Bản đồ rỗng’ cho biết số ảnh mà lớp mục tiêu không cung cấp tín hiệu định vị ở phép đo này.

- ResNet-50 [lưới ca](./figures/w4/gradcampp_resnet50_cases.png), [danh sách ảnh](./figures/w4/gradcampp_resnet50_cases.csv).
- ConvNeXt-Tiny [lưới ca](./figures/w4/gradcampp_convnext_tiny_cases.png), [danh sách ảnh](./figures/w4/gradcampp_convnext_tiny_cases.csv).
- Swin-Tiny [lưới ca](./figures/w4/gradcampp_swin_tiny_cases.png), [danh sách ảnh](./figures/w4/gradcampp_swin_tiny_cases.csv).

[Kết quả định lượng](./figures/w4/gradcampp_quant_vs_gt_mask.json)

![So sánh Grad-CAM++ trên cùng ảnh](./figures/w4/gradcampp_compare_3models.png)

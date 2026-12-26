# Stage 4.5.1 — Bản sửa và kiểm chứng khoa học

## Phạm vi

Kiểm toán Figshare tại `5b2d68c`. Đầu vào là manifest chính thức, checkpoint epoch 24, snapshot, summary, history và cache Train/Validation của `resnet50_unet`. Bản gốc dùng để đọc. Tất cả CSV, JSON, log và hình mới nằm trong `outputs/thesis_experiments/04_5_segmentation/4.5.1-integrity-v1/`.

## Thay đổi và bằng chứng

| File | Thay đổi |
|---|---|
| `data/binary_mask.py`, `data/dataset.py` | Đọc Unicode, giữ bit depth khi đọc mask, kiểm tra nhị phân và kích thước trước augmentation. Figshare thiếu GT gây lỗi. Resize mask chỉ định nearest. |
| `train/metrics_seg.py` | Kiểm tra shape trước phép giao, từ chối giá trị lỗi, kiểm tra probability trước resize/threshold. Mỗi probability và GT mang ID/PID đối chiếu với metadata. Dice/IoU dùng số pixel giao trên các tập cùng lưới. |
| `train/train_seg.py` | Nhận ID từ batch, dùng GT gốc hợp lệ, kiểm tra config size và norm; bỏ GT rỗng khỏi tumor-only ở 224. Dùng kích thước thật cho latency. Chia loss theo số microbatch thực trong cửa sổ cuối. Ghi preprocessing và config fingerprint vào checkpoint mới. Đặt seed cho RNG riêng của train augmentation. |
| `train/seg_provenance.py`, `train/predict_seg.py` | Nạp snapshot/summary cạnh checkpoint, đối chiếu SHA, kiến trúc, epoch, threshold, preprocessing; strict load state. Với baseline cũ, kiểm SHA snapshot và đối chiếu preprocess từ blob Git tại commit của run. Xuất cache theo split/mode với danh sách ID, precision, fingerprint; chỉ công bố sau khi ghi xong cả hai split. |
| `train/check_segmentation.py`, `train/seg_replay.py` | Kiểm tra độc lập PNG, metadata, GT và tọa độ, metrics từng ảnh/lớp/PID, sweep, bootstrap; replay FP32 trực tiếp từ trọng số. HD95 dùng điểm biên và KD-tree, độc lập với distance transform trong training. |
| `tests/test_segmentation_integrity.py` | Đối chứng âm tổng hợp, kiểm tra mutant CSV/summary/provenance, exit code và giao diện xuất cache. |
| Tài liệu | Thêm review trước sửa, bản sửa, báo cáo test, handoff; đưa hai protocol thiết kế vào `docs/experiments/04_5_segmentation/`. Cập nhật `EXPERIMENT_PROGRESS.md`. |

## Ảnh, mask và tọa độ

| Split | Ảnh / PID | Kích thước gốc | GT 0/255 | GT 0/1 | GT biến mất ở 224 | Diện tích GT gốc min / median / max (px) | Sau resize |
|---|---:|---|---:|---:|---:|---|---|
| Train | 2.151 / 162 | 2.151 ảnh 512×512 | 2.151 | 0 | 0 | 255 / 3.329 / 25.461 | 48 / 638 / 4.873 |
| Validation | 458 / 34 | 443 ảnh 512×512 và 15 ảnh 256×256 | 458 | 0 | 0 | 163 / 3.815 / 18.105 | 57 / 744,5 / 3.464 |

Tất cả 2.609 GT đều có foreground ở cả hai độ phân giải. Kết quả đọc mask của lần train cũ trùng với bộ đọc mới cho các file này. Lỗi tính Dice=1 nếu cả hai mask rỗng trong vòng chọn checkpoint có khả năng xảy ra trong mã cũ; số ảnh Validation có thể kích hoạt lỗi là **0**. History có 34 epoch, đỉnh ở epoch 24 với Dice 0,760423 trên lưới 224 ở ngưỡng 0,50. Cửa sổ tích lũy cuối epoch của lượt cũ chỉ có một microbatch (7 ảnh) nhưng loss chia 2; không thể suy ra quỹ đạo tối ưu hóa giả định sau sửa từ một checkpoint. Điều này không làm mất khả năng tái lập dự đoán của checkpoint đã chọn.

Kích thước preprocessing trong default config và snapshot đều là 224. Đường suy luận resize AREA toàn ảnh → chuẩn hóa ImageNet → logits → sigmoid → bilinear về H,W gốc → threshold. Kiểm tra hình chữ nhật tổng hợp đối chiếu trọng tâm, biên và Dice. Các bảng `small_tumor_resize_audit.csv`, `resize_by_split.csv`, `resize_by_class.csv`, `resize_by_pid.csv` ghi diện tích và phân bố cho toàn cohort.

## Metrics trên 458 ảnh Validation

| Chỉ số | Stage 4.5 | Tính lại |
|---|---:|---:|
| Dice theo ảnh có u | 0,761473 | 0,761473 |
| Mean IoU | 0,666488 | 0,666488 |
| Dice trung bình đều 34 PID | 0,758604 | 0,758604 |
| IoU trung bình đều 34 PID | 0,671886 | 0,671886 |
| HD95 mean / median (px) | 25,5107 / 11,1803 | 25,5107 / 11,1803 |
| Empty predictions Train / Val | 28 / 13 | 28 / 13 |

Dice có median 0,858109, SD mẫu 0,254273. IoU có median 0,751481, SD 0,257156. HD95 dùng biên 8-neighbor, gộp khoảng cách Euclid hai hướng rồi lấy percentile 95. Có 445 giá trị hợp lệ (SD 35,054684 px); 13 mask rỗng một phía cho NaN. Trung bình HD95 chỉ mô tả các ca xác định được biên dự đoán. Đơn vị là pixel của từng ảnh gốc, gồm cả 15 ảnh 256×256; không có quy đổi sang mm.

## Paired cluster bootstrap

10.000 lần lấy mẫu có hoàn lại 34 PID, seed 20261220. Giữ toàn bộ lát của PID được lấy, lặp lại cùng chỉ số PID ở cả hai ngưỡng. Với Dice/IoU theo ảnh, lấy tổng điểm các lát chia tổng số lát được lấy. Với Patient Macro Dice, lấy trung bình đều điểm trung bình của các PID được lấy. CI percentile 2,5–97,5%.

| Estimand | 0,35 [CI 95%] | 0,50 [CI 95%] | Hiệu 0,35 − 0,50 [CI 95%] |
|---|---|---|---|
| Dice theo ảnh | 0,76147 [0,70393; 0,81373] | 0,75756 [0,69855; 0,81089] | +0,00391 [0,00165; 0,00638] |
| IoU theo ảnh | 0,66649 [0,60495; 0,72499] | 0,66253 [0,59925; 0,72268] | +0,00395 [0,00105; 0,00699] |
| Dice theo PID | 0,75860 [0,68267; 0,82456] | 0,75382 [0,67625; 0,82128] | +0,00478 [0,00064; 0,01052] |

0,35 đứng đầu lưới Validation [0,35; 0,65], bước 0,05. Vì chọn ngưỡng trên cùng Validation, CI mô tả so sánh ở cohort phát triển và chưa điều chỉnh cho bước chọn ngưỡng.

## Phân bố lỗi

| Lớp | N | Dice | IoU | Empty |
|---|---:|---:|---:|---:|
| Glioma | 213 | 0,672085 | 0,563913 | 10 |
| Meningioma | 107 | 0,857388 | 0,785332 | 3 |
| Pituitary | 138 | 0,825072 | 0,732663 | 0 |

13 ảnh rỗng tập trung ở 6 PID, trong đó 5 PID có từ hai ảnh rỗng. Hai PID có ba ca là `fig_106534` và `fig_MR053241C`. Có 26 ảnh Dice=0, gồm 13 mask rỗng và 13 mask có foreground nhưng không giao GT. Trong số các Dice dương, thấp nhất là `figshare_3003` (0,004209), `figshare_2122` (0,015203), `figshare_1075` (0,029573). Chọn Dice <0,50 làm ngưỡng mô tả lỗi trong báo cáo này: có 54 lát thuộc 16 PID, 13 PID có ít nhất hai lát như vậy. Tương quan Spearman giữa Dice và tỷ lệ diện tích GT là 0,1414. Các con số mô tả mối liên hệ trên Validation, chưa xác định cơ chế lâm sàng. Xem `errors_by_pid.csv`, `empty_prediction_analysis.csv`, `lowest_dice.csv` và hình `dice_by_gt_area.png`.

## Provenance và giới hạn

Checkpoint SHA-256 `ffbd5e8bac0910be554547acc435fbc87288e61d3f9e59b0f248f0b568234810`. Export gốc ghi SHA checkpoint và manifest nhưng không lưu fingerprint đầy đủ của default preprocessing. Đối chiếu snapshot segmentation, Git blob default config từ commit 6b1de9a, state dict strict và replay cùng batch size 16. Fingerprint được tính hồi cứu là `4d6a1807c3ac8176fc5fc3bf92520f94a56113ce9de3b324cb361dd199c72a29`. Replay chứng minh tương thích ở độ chính xác PNG uint16 và binary mask trên máy kiểm toán; PNG cũ không bảo toàn toàn bộ bit của float32. Không có log để khôi phục từng phép augmentation ngẫu nhiên của lần train cũ. Không có bằng chứng cần retrain baseline.


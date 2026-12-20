# Báo cáo đối chiếu Grad-CAM++ Legacy vs Corrected trên 455 ảnh Figshare Test (Giai đoạn 3.1)

Script thực thi: [stage3_gradcam_eval_test.py](../../../train/stage3_gradcam_eval_test.py).
Dữ liệu đầu ra:
- `gradcam_legacy/` (`gradcampp_quant_vs_gt_mask.json`, `per_image_{model}.csv`)
- `gradcam_corrected/` (`gradcampp_quant_vs_gt_mask.json`, `per_image_{model}.csv`)
- `gradcam_comparison.csv` (bảng đầy đủ 3 tập con: `all_455`, `non_empty_own`, `non_empty_shared`)
- `gradcam_forward_checks.json`
- `figures/` (`gradcam_compare_{resnet50,convnext_tiny,swin_tiny}.png`, `gradcam_compare_fig_103673_3models.png`)

Cấu hình đã được khóa hoàn toàn trên tập Validation trước khi chạy Test; không thay đổi checkpoint, không thay đổi split, không lựa chọn phương pháp dựa trên Test.

## 1. Kiểm tra tương đương Forward (455/455 ảnh Test)

| Mô hình | Target Layer (Legacy → Corrected) | Gradient Rule (Corrected) | Max \|ΔLogit\| | Max \|ΔProb\| | Số ảnh đổi lớp dự đoán | Khớp `predictions_test.csv` |
|---|---|---|---:|---:|---:|---:|
| ResNet-50 | `layer4[-1]` → `layer4[-1]` | `standard_autograd` | `0.00e+00` | `0.00e+00` | `0 / 455` | `455 / 455` |
| ConvNeXt-Tiny | `stages[-1]` → `stages[-1]` | `modified_gradient_ln_sigma_detach` | `7.15e-07` | `2.38e-07` | `0 / 455` | `455 / 455` |
| Swin-Tiny | `layers[-1].blocks[-1].norm1` → `norm` | `standard_autograd` | `0.00e+00` | `0.00e+00` | `0 / 455` | `455 / 455` |

→ Mọi thay đổi chỉ phục vụ tính toán bản đồ giải thích; kết quả phân loại và xác suất giữ nguyên hoàn toàn (sai số số học FP32 `≤ 7.15e-7` ở ConvNeXt do tái tính LayerNorm).

## 2. Kết quả định lượng trên toàn bộ 455 ảnh Test (`all_455`)

*Mức ngẫu nhiên (Mean Tumor Area Ratio trên 455 ảnh Test) = `0.0167` (`1.67%`).*

| Mô hình | Cấu hình | Empty CAM | Empty Rate | Pointing Game | Energy in Mask | Energy (Đúng) | Energy (Sai) |
|---|---|---:|---:|---:|---:|---:|---:|
| ResNet-50 | legacy | 0 / 455 | 0.00% | 15.16% | 0.0851 | 0.0882 | 0.0580 |
| ResNet-50 | corrected | 0 / 455 | 0.00% | 15.16% | 0.0851 | 0.0882 | 0.0580 |
| ConvNeXt-Tiny | legacy | 437 / 455 | 96.04% | 0.66% | 0.0040 | 0.0039 | 0.0061 |
| ConvNeXt-Tiny | **corrected** | **0 / 455** | **0.00%** | **31.65%** | **0.0725** | **0.0752** | **0.0404** |
| Swin-Tiny | legacy | 24 / 455 | 5.27% | 6.59% | 0.0310 | 0.0334 | 0.0100 |
| Swin-Tiny | **corrected** | **0 / 455** | **0.00%** | **4.40%** | **0.0315** | **0.0328** | **0.0190** |

## 3. Phân tích trên tập con không rỗng (`non_empty_own` và `non_empty_shared`)

### 3.1. Tập con không rỗng của từng cấu hình (`non_empty_own`)
| Mô hình | Cấu hình | n | Pointing Game | Energy in Mask | Energy (Đúng) | Energy (Sai) |
|---|---|---:|---:|---:|---:|---:|
| ResNet-50 | legacy / corrected | 455 | 15.16% | 0.0851 | 0.0882 | 0.0580 |
| ConvNeXt-Tiny | legacy | 18 | 16.67% | 0.1019 | 0.1347 | 0.0364 |
| ConvNeXt-Tiny | corrected | 455 | 31.65% | 0.0725 | 0.0752 | 0.0404 |
| Swin-Tiny | legacy | 431 | 6.96% | 0.0328 | 0.0350 | 0.0112 |
| Swin-Tiny | corrected | 455 | 4.40% | 0.0315 | 0.0328 | 0.0190 |

### 3.2. Tập con chung không rỗng ở CẢ hai cấu hình (`non_empty_shared`)
| Mô hình | Cấu hình | n chung | Pointing Game | Energy in Mask | Energy (Đúng) | Energy (Sai) |
|---|---|---:|---:|---:|---:|---:|
| ResNet-50 | legacy vs corrected | 455 | 15.16% vs 15.16% | 0.0851 vs 0.0851 | 0.0882 vs 0.0882 | 0.0580 vs 0.0580 |
| ConvNeXt-Tiny | legacy vs corrected | 18 | 16.67% vs 11.11% | 0.1019 vs 0.0481 | 0.1347 vs 0.0600 | 0.0364 vs 0.0242 |
| Swin-Tiny | legacy vs corrected | 431 | 6.96% vs 4.41% | 0.0328 vs 0.0320 | 0.0350 vs 0.0332 | 0.0112 vs 0.0197 |

## 4. Nhận xét khoa học

1. **Khắc phục triệt để CAM rỗng:** Trên toàn bộ 455 ảnh Test, tỷ lệ CAM rỗng giảm từ **96.04% → 0.00%** ở ConvNeXt-Tiny và từ **5.27% → 0.00%** ở Swin-Tiny; ResNet-50 giữ nguyên **0.00%**.
2. **ConvNeXt-Tiny (`corrected`, modified gradient LN $\sigma$-detach):** Đạt Pointing Game cao nhất trong cả ba kiến trúc (**31.65%**, gần gấp đôi ResNet-50 `15.16%`) và Energy Inside Mask **0.0725** (gấp **4.34 lần** mức ngẫu nhiên `0.0167`), với năng lượng trong u của ca dự đoán đúng cao hơn rõ so với ca sai (`0.0752` vs `0.0404`). Trên tập con chung rất nhỏ `n = 18` mà `legacy` không rỗng, `legacy` có năng lượng tập trung cao (`0.1019`) do thiên lệch chọn lọc (chỉ các điểm cực trị dương còn sót sau triệt tiêu).
3. **Swin-Tiny (`corrected`, `backbone.norm`):** Loại bỏ hoàn toàn 24 CAM rỗng và đạt Energy Inside Mask toàn tập gần tương đương `legacy` (`0.0315` vs `0.0310`, gấp ~1.89 lần ngẫu nhiên), nhưng Pointing Game giảm nhẹ (`4.40%` vs `6.59%`, và `4.41%` vs `6.96%` trên tập chung `n = 431`). Nguyên nhân kiến trúc: `backbone.norm` nằm sau tầng self-attention cuối cùng nên đặc trưng tại mỗi ô `7×7` đã trộn ngữ cảnh toàn cục, làm bản đồ khuếch tán hơn so với `norm1` trước attention. Đây là đánh đổi khách quan giữa tính bảo toàn tuyến tính đến đầu phân loại và độ sắc nét cục bộ trên kiến trúc Transformer — cần báo cáo trung thực trong khóa luận.
4. **Đánh giá ca sai & bệnh nhân `fig_103673`:** Cả ba mô hình đều có Energy Inside Mask trên ảnh dự đoán đúng cao hơn ảnh dự đoán sai (ResNet `0.0882` vs `0.0580`; ConvNeXt `0.0752` vs `0.0404`; Swin `0.0328` vs `0.0190`). Hình đối chiếu `MRI gốc | Ground Truth Mask | Grad-CAM++ Legacy | Grad-CAM++ Corrected` cho từng mô hình và riêng `fig_103673` (`figshare_256`) đã được xuất trong thư mục `figures/`.

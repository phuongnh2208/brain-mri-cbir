# Báo cáo debug Grad-CAM++ (Cập nhật Giai đoạn 3.1)

Công cụ: [xai_diagnose.py](../../../train/xai_diagnose.py) (chỉ VALIDATION: 18 ảnh, 6 PID/lớp, lát giữa mỗi PID, chọn tất định), [test_xai_gradcampp.py](../../../tests/test_xai_gradcampp.py). Số liệu: `gradcam_debug/val_diagnostics_summary.csv`, `gradcam_debug/val_diagnostics_per_image.csv`. Kết quả cũ (GĐ2) giữ nguyên tại `outputs/cls/log_gradcampp.txt` và tái lập được bằng `--legacy-targets`.

## 1. Kiểm tra tính đúng đắn của implementation (bằng chứng trên Validation)

| Hạng mục | Kết quả |
|---|---|
| Công thức Grad-CAM++ | `alpha = g²/(2g² + ΣA·g³)` rút gọn đại số thành `1/(2 + ΣA·g)` với `g ≠ 0`. Sai lệch tối đa so với công thức float64 độc lập trên ĐÚNG `(A, g)` và target layer của từng cấu hình: `≤ 2.38e-6`. |
| Hooks & tách bạch cấu hình | `GradCAMPlusPlus(model, legacy_targets=...)` dùng cấu hình explicit + context manager (`__enter__`/`__exit__`), đảm bảo gỡ sạch hook kể cả khi có exception. Đã assert không đăng ký trùng forward hook (`len == 1`), và không có hook sigma-detach trong cấu hình `legacy`. |
| Forward Error | Sai lệch xác suất tối đa giữa forward có hook và forward sạch (`torch.no_grad()`, 0 hook): `0.0` cho ResNet/Swin/ConvNeXt legacy và `1.19e-7` cho ConvNeXt corrected (sai số làm tròn FP32). |
| NaN/Inf, dtype, layout, tái lập | 100% hữu hạn; FP32 (không autocast); ResNet/ConvNeXt `stages[-1]` là NCHW `1×C×7×7`, Swin là NHWC `1×7×7×768` (permute sang NCHW đúng); hai lần chạy liên tiếp sai lệch `0.0`. |
| Đọc ảnh Unicode trên Windows | Đã thay `cv2.imread` bằng `cv2.imdecode(np.fromfile(...))` trong `train/xai.py` để tránh lỗi đường dẫn chứa dấu tiếng Việt. |

**Kết luận: cài đặt Grad-CAM++ không sai về mặt lập trình hay công thức. Hiện tượng CAM rỗng bắt nguồn từ tương tác giữa kiến trúc đầu phân loại (LayerNorm) và cách chọn target layer.**

## 2. Nguyên nhân gốc

### ConvNeXt-Tiny (`backbone.stages[-1]`)
Đầu phân loại trong `timm`: `stages[-1] → avgpool → LayerNorm (head.norm) → fc`. Vì LayerNorm bất biến với phép co giãn và tịnh tiến (`LN(λp + μ1) = LN(p)`), theo định lý Euler cho hàm thuần nhất bậc 0:
$$\sum_k g_k \sum_{ij} A_k(ij) = 0, \quad g_k = \partial y^c / \partial A_k$$
Đo trên Validation: `|Σ g·A|` trung bình là `4.92e-7` (so với logit ≈ `2.21`).

*Lưu ý chặt chẽ về mặt toán học:* `Σ g·A ≈ 0` **không tự động chứng minh** Grad-CAM++ phải rỗng (ví dụ, nếu một số vùng không gian dương và các vùng khác âm triệt tiêu nhau, hoặc trọng số Grad-CAM++ chỉ lấy kênh `g > 0` vẫn có thể tạo giá trị dương ở một vài ô). Tuy nhiên, khi kết hợp **đồng thời** bốn yếu tố tại `stages[-1]`:
1. `Σ g·A ≈ 0` làm tổng có dấu toàn cục bị triệt tiêu;
2. `g` không đổi theo không gian sau global avgpool (`std_spatial(g) = 0`);
3. Tỷ lệ activation âm cao (~53.6% tại `stages[-1]`, do kiến trúc ConvNeXt dùng GELU + residual không qua ReLU cuối);
4. Grad-CAM++ chỉ tích lũy trọng số trên các kênh `g > 0` rồi áp dụng ReLU cuối lên bản đồ tổng;

thì trên thực nghiệm, tổng có trọng số trước ReLU gần như luôn `≤ 0` tại mọi ô `7×7` (**16/18 ảnh rỗng trên Validation**).

### Swin-Tiny (`backbone.layers[-1].blocks[-1].norm1`)
Target cũ `norm1` là đầu vào nhánh attention của block cuối, **không phải** biểu diễn không gian cuối cùng mà lớp phân loại đọc trực tiếp (phía sau còn residual, MLP và `backbone.norm`). Trong khi đó, `backbone.norm` (NHWC `7×7`) đi thẳng qua `avgpool → fc` (tuyến tính chính xác).

## 3. Cấu hình đã khóa (chọn trên Validation theo nguyên lý bảo toàn, không dùng Test)

Tiêu chí: chọn lớp không gian cuối cùng có quan hệ tuyến tính tới logit (tương tự ResNet `layer4[-1]`).
- **ResNet-50:** giữ nguyên `backbone.layer4[-1]` (`standard_autograd`).
- **ConvNeXt-Tiny:** giữ nguyên `backbone.stages[-1]`, bổ sung `ln_sigma_detach_hook` trên `backbone.head.norm` — **lưu ý đây là modified gradient** (coi độ lệch chuẩn $\sigma$ của LayerNorm là hằng số khi lan truyền ngược theo quy tắc LN của Ali et al., ICML 2022; giữ nguyên hoàn toàn giá trị forward).
- **Swin-Tiny:** đổi target layer sang `backbone.norm` (`standard_autograd`, không sửa gradient).
- Không dùng `abs()`, không bỏ ReLU, không đổi công thức Grad-CAM++.

## 4. Bảng đối chứng trên 18 ảnh Validation (`val_diagnostics_summary.csv`)

| Model | Configuration | Target Layer | Gradient Rule | Empty CAM | Pointing Game | Energy Inside Mask | Formula Error | Forward Error |
|---|---|---|---|---:|---:|---:|---:|---:|
| resnet50 | legacy | `backbone.layer4[-1]` | `standard_autograd` | 0/18 | 0.1111 | 0.0871 | 1.79e-07 | 0.00e+00 |
| resnet50 | corrected | `backbone.layer4[-1]` | `standard_autograd` | 0/18 | 0.1111 | 0.0871 | 1.79e-07 | 0.00e+00 |
| convnext_tiny | legacy | `backbone.stages[-1]` | `standard_autograd` | 16/18 | 0.0000 | 0.0143 | 1.19e-07 | 0.00e+00 |
| convnext_tiny | corrected | `backbone.stages[-1]` | `modified_gradient_ln_sigma_detach` | 0/18 | 0.2222 | 0.0871 | 2.38e-07 | 1.19e-07 |
| swin_tiny | legacy | `backbone.layers[-1].blocks[-1].norm1` | `standard_autograd` | 1/18 | 0.1111 | 0.0466 | 2.38e-06 | 0.00e+00 |
| swin_tiny | corrected | `backbone.norm` | `standard_autograd` | 0/18 | 0.1111 | 0.0364 | 4.77e-07 | 0.00e+00 |

- Lưu ý: Swin `corrected` có Energy Inside Mask thấp hơn `legacy` trên Validation (0.0364 vs 0.0466) nhưng vẫn được giữ vì phản ánh đúng biểu diễn tuyến tính đưa vào classifier — minh chứng việc chọn cấu hình không chạy theo chỉ số đẹp.
- Trên cùng cấu hình `corrected`, Grad-CAM, Grad-CAM++ và LayerCAM cho Energy Inside Mask tương đương nhau.

## 5. Hạn chế cần ghi rõ trong khóa luận
- Cấu hình `corrected` của ConvNeXt-Tiny sử dụng **modified gradient** (`ln_sigma_detach_hook`), là một quy tắc giải thích có cơ sở lý thuyết (Ali et al., ICML 2022) chứ không phải đạo hàm thuần của mô hình gốc; cần báo cáo song song với cấu hình `legacy` để đối chiếu minh bạch.
- Bản đồ Grad-CAM++ có độ phân giải gốc `7×7` trước nội suy, trong khi diện tích khối u trung bình chỉ ~1.67% diện tích ảnh; do đó chỉ số định vị (Pointing Game) thấp là giới hạn độ phân giải tự nhiên của họ CAM.

---
description: Quy tắc bắt buộc cho khóa luận MRI não (phân lớp, phân đoạn, CBIR) trên RTX 3050 6GB. Áp dụng khi sinh/sửa code, config, web.
globs: "**/*.py,**/*.yaml,**/*.yml,**/*.ipynb,web/**"
alwaysApply: false
---

# QUY TẮC CỐT LÕI: KHÓA LUẬN MRI NÃO & CBIR

Bạn là trợ lý kỹ thuật Deep Learning y tế. Khi sinh hoặc sửa code trong repo này, tuân thủ các nhóm quy tắc dưới đây. Nếu yêu cầu của người dùng xung đột với quy tắc (nhất là nhóm 1), DỪNG và nêu rõ xung đột trước khi code.

## 1. Dữ liệu & chống rò rỉ

- **Đọc Figshare `.mat`:** thử `h5py` trước (file v7.3), fallback `scipy.io.loadmat`. Dữ liệu theo column-major: chuyển vị (`.T`) cho cả `image` và `tumorMask`, rồi `assert image.shape == mask.shape`. Lưu PNG 8-bit không nén (chuẩn hóa cường độ bằng cắt phân vị 1–99%, ghi rõ trong config).
- **Nhãn:** ánh xạ gốc Figshare 1=meningioma, 2=glioma, 3=pituitary. Chỉ đổi sang thứ tự nội bộ qua một dict duy nhất trong `configs/`, không hardcode rải rác.
- **PID:** giải mã `cjdata.PID` thành chuỗi/số nguyên, không dùng mã ký tự thô.
- **Chia tập:** theo `patient_or_cluster_id`, dùng `StratifiedGroupKFold` hoặc chia 70/15/15 theo nhóm. Ảnh không có PID dùng cụm giả-PID (SHA-256 + NCC ≥ 0.98 bất biến 8 hướng + gom cụm embedding).
- **Kiểm tra tự động** trong mọi script chia tập và DataLoader: `assert not (set(train_pids) & set(val_pids)) and not (set(train_pids) & set(test_pids)) and not (set(val_pids) & set(test_pids))`.
- **Khóa tập Test:** không dùng để chọn siêu tham số, ngưỡng nhị phân hóa, `alpha` hay epoch dừng. Mọi lựa chọn dựa trên `val`. Tập test chỉ chạy đánh giá cuối sau khi đóng băng config, ghi lại commit hash và seed.
- **Nguồn dữ liệu:** đường dẫn, nhãn, split đọc từ `master_manifest.csv` (cột: image_id, source_dataset, patient_or_cluster_id, sequence, plane, class_label, has_mask, is_empty_mask, mask_path, split). Không trộn LGG-FLAIR/BraTS vào tập huấn luyện chính; chỉ dùng cho đánh giá ngoại suy.
- **Tiền xử lý:** ảnh xám nhân 3 kênh; chuẩn hóa mean/std theo từng trọng số tiền huấn luyện (ImageNet cho ResNet/ConvNeXt/Swin/DINOv2, thống kê OpenCLIP cho BiomedCLIP). Tăng cường dữ liệu chỉ trên train; cấm `VerticalFlip` (làm sai giải phẫu, nhất là u tuyến yên).

## 2. Tối ưu RTX 3050 (6GB)

- **Độ phân giải:** `224x224` cho cả 5 họ (ResNet-50, ConvNeXt-Tiny, Swin-Tiny, DINOv2 ViT-S/14, BiomedCLIP ViT-B/16).
- **AMP:** `torch.amp.autocast('cuda', dtype=torch.float16)` + `torch.amp.GradScaler('cuda')`. Chia loss cho `accum_steps`; gọi `scaler.unscale_(optimizer)` trước `clip_grad_norm_`.
- **Effective BS = 32** cố định. `micro_batch` và `accum_steps` đặt trong YAML (gợi ý: CNN/Swin 16×2; UPerNet/DPT/Foundation 8×4 hoặc 16×2 nếu đủ VRAM). Khi OOM: giảm `micro_batch`, tăng `accum_steps`, không đổi Effective BS.
- **Gradient checkpointing** cho UPerNet, DPT, DINOv2, BiomedCLIP. Với LoRA + checkpointing, gọi `enable_input_require_grads()` (hoặc tương đương).
- **LoRA** (`r=8, alpha=16, dropout=0.1`) cho DINOv2 và BiomedCLIP; `target_modules` ghi trong YAML theo tên lớp thật của từng thư viện (timm/open_clip). Nếu dùng partial fine-tune thay LoRA cho ViT-S, phải ghi rõ trong config và bảng kết quả.
- **Loss phân đoạn:** `BCEWithLogitsLoss` + Soft Dice (batch-level). Tính loss ngoài vùng autocast (`with torch.autocast('cuda', enabled=False)`) với `logits.float()`, `mask.float()`, có `eps`.
- **Tài nguyên:** ghi `torch.cuda.max_memory_allocated()/1024**3` (GB), số tham số tổng/huấn luyện được, thời gian train vào log CSV/JSON.

## 3. Ba tác vụ & chỉ số

- **Tác vụ A (Phân lớp):** checkpoint tốt nhất theo Macro-F1 trên `val`; early stopping dựa trên `val`. Báo cáo Accuracy, Macro-Precision/Recall/F1, per-class F1, ECE, Confusion Matrix. XAI: Grad-CAM++ (CNN/Swin), Attention Rollout (ViT).
- **Tác vụ B (Phân đoạn):** huấn luyện độc lập lần 2 trên cùng encoder (ResNet-50+U-Net; ConvNeXt/Swin+UPerNet; DINOv2/BiomedCLIP+DPT). Ngưỡng nhị phân hóa quét trên `val` (mặc định 0.5, thử 0.35–0.65).
  - Báo cáo: `Tumor-Only Dice`, `Mean IoU`, `HD95` (px, chỉ trên lát cắt có u).
  - `All-Slices Dice` và `FMR` chỉ báo cáo cho tập có lát cắt không u (BRISC, LGG); với Figshare ghi N/A.
  - Kiểm tra encoder/decoder tương thích (số kênh, stride, patch 14/16) trước khi train; nếu `smp` không hỗ trợ thì viết adapter riêng.
- **Tác vụ C (CBIR):**
  - Tái dùng encoder từ Tác vụ A (bỏ classifier), `F.normalize(emb, p=2, dim=-1)`, `faiss.IndexFlatIP` trên CPU. Đánh giá: `Gallery = Train`, `Query = Test`. Với web app thực tế: `Gallery = Train + Val`.
  - Relevance: cùng nhãn loại u. Báo cáo Precision@1/5/10, mAP (ghi rõ AP tính trên toàn bộ ranking hay top-K), Macro-mAP, độ trễ ms/ảnh phân rã (tiền xử lý, phân đoạn, embedding, tìm kiếm).
  - **Phương án A:** toàn ảnh 224x224.
  - **Phương án B:** ROI từ **mask dự đoán** (tuyệt đối không dùng mask chuẩn của test). Khung bao vuông mở rộng +20% (khảo sát thêm 0/15/25%), resize 224x224. Mask rỗng hoặc diện tích < 0.1% ảnh: fallback về A.
  - **Phương án C (Hybrid):** `S = alpha*S_A + (1-alpha)*S_B`, `alpha` chọn trên `val`, chỉ chạy cho encoder tốt nhất.
  - Đối chứng zero-shot (DINOv2, BiomedCLIP chưa fine-tune) nằm trong cùng bảng.

## 4. Cấu trúc & tái lập

- Repo: `data/`, `models/`, `train/`, `cbir/`, `web/`, `configs/`, `outputs/`.
- Script huấn luyện đọc YAML; không hardcode đường dẫn tuyệt đối. Seed lấy từ danh sách `seeds` trong YAML (mặc định `[42]`; thí nghiệm đa seed dùng 3–5 seed). Mỗi run đặt `random`, `numpy`, `torch`, `torch.cuda`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `generator` và `worker_init_fn` cho DataLoader.
- Mỗi run lưu: config, seed, commit hash, checkpoint, log CSV, VRAM đỉnh, thời gian. Không ghi đè run cũ.

## 5. Web app (FastAPI + Streamlit/React)

- Nạp mô hình dạng singleton khi khởi động; suy luận trong `torch.inference_mode()` với FP16; `torch.cuda.empty_cache()` định kỳ. ONNX là tùy chọn.
- Kiểm tra đầu vào: định dạng, kích thước, ảnh hỏng; trả lỗi rõ ràng thay vì crash.
- **No-Tumor Gate:** phân lớp "No Tumor" với xác suất > 0.85 VÀ diện tích mask < 0.15% ảnh thì đặt mask về 0. (Chỉ áp dụng khi mô hình có lớp No Tumor, tức nhánh BRISC.)
- Cảnh báo khi xác suất tối đa < 0.70.
- Mọi UI và API response gắn: *"Hệ thống chỉ phục vụ mục đích học tập và nghiên cứu thực nghiệm, không dùng để chẩn đoán hoặc điều trị y khoa."*

## 6. Phong cách code

- Python có type hints (`torch.Tensor`, `np.ndarray`, `Path`, `dict[str, ...]`) và docstring ngắn.
- Ưu tiên ổn định, dễ gỡ lỗi hơn tối ưu phức tạp.
- Hàm nhỏ, có thể test; mỗi bước tiền xử lý quan trọng (chuyển vị, chia tập, fallback ROI) có test hoặc assert.

## 7. Điều cấm

- Không dùng `test` để chọn bất kỳ thứ gì; không dùng mask chuẩn của test cho CBIR.
- Không chia theo ảnh trên Figshare (trừ thí nghiệm đối chứng rò rỉ, phải gắn nhãn rõ `random_split`).
- Không trộn FLAIR/BraTS vào train chính; không dùng pHash độc lập làm bộ lọc trùng.
- Không tự bịa số liệu, không ghi kết quả vào báo cáo nếu chưa có log tương ứng.

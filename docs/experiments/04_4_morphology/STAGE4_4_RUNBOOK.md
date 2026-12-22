# Gemini Neon · Full Validation · 4.4.2.1-v1

Từ thư mục gốc, dùng môi trường Python đã chạy 4.2 và cache của cả năm encoder. Lệnh thứ nhất kiểm lock trước khi đọc dữ liệu. Nếu checker phát hiện sai khác, dừng trước khi vẽ hoặc sử dụng bảng kết quả.

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:OMP_NUM_THREADS = '2'
& $py -m cbir.evaluate_morphology --split val --protocol-locked
if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed' }
& $py -m cbir.check_morphology --split val
if ($LASTEXITCODE -ne 0) { throw 'Integrity check failed' }
& $py -m cbir.visualize_morphology --split val
if ($LASTEXITCODE -ne 0) { throw 'Visualization failed' }
```

Kết quả ghi vào outputs/thesis_experiments/04_4_morphology/4.4.2.1-v1/validation/. Bộ chấm cần cache 4.2 cục bộ; thư mục docs chỉ chứa Markdown. Khi đọc báo cáo, dùng đúng thư mục phiên bản có checker PASS. ranking_scores.npz lưu điểm FP32 của toàn gallery dùng cho đối soát near-tie.

Để tái lập kiểm thử, chạy `python -m unittest discover -s tests -v`, `python tests/test_xai_gradcampp.py`, rồi `python -m cbir.evaluate_morphology --split smoke` và `python -m cbir.check_morphology --split smoke` bằng cùng interpreter.

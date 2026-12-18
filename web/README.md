# NeuroCBIR Web App (React + Node.js)

Ứng dụng Web trực quan hóa 3 tác vụ của khóa luận (**Phân lớp – Phân đoạn – Truy xuất CBIR**) với giao diện tối giản sáng (*Clean Clinical Light*) và kiến trúc **Model Adapter** chừa sẵn chỗ để gắn model AI (FastAPI / PyTorch / FAISS).

## Cấu trúc thư mục
- `web/server/`: Backend Node.js (Express + Multer), kiểm tra định dạng/ảnh hỏng, cung cấp ảnh mẫu MRI thật từ Figshare/BRISC và chuyển đổi mượt giữa `mockAdapter` và `pythonAdapter`.
- `web/frontend/`: Frontend React + Vite + Tailwind CSS + Framer Motion.

## Chạy cục bộ (2 terminal PowerShell)

**1. Khởi động Backend Node.js (cổng `4000`):**
```powershell
cd web/server
npm install
npm run dev
```

**2. Khởi động Frontend React (cổng `5173`):**
```powershell
cd web/frontend
npm install
npm run dev
```
Mở trình duyệt tại `http://localhost:5173`.

## Cách gắn Model AI thật sau này (không cần sửa code React)
1. Triển khai dịch vụ suy luận Python FastAPI (cổng `8000`) với 2 endpoint `GET /health` và `POST /predict` trả về đúng schema JSON trong `web/server/src/adapters/mockAdapter.js`.
2. Tạo tệp `web/server/.env` (dựa trên `.env.example`):
```env
PORT=4000
MODEL_MODE=python
PYTHON_API_URL=http://127.0.0.1:8000
```
3. Khởi động lại `web/server` — thanh trạng thái trên giao diện sẽ tự động chuyển từ **Mock Mode** sang **Live AI Model**.

import multer from 'multer';
import path from 'path';
import { CONFIG } from '../config.js';

const ALLOWED_EXTS = new Set(['.png', '.jpg', '.jpeg', '.tif', '.tiff', '.mat']);

const storage = multer.memoryStorage();

export const uploadMiddleware = multer({
  storage,
  limits: {
    fileSize: CONFIG.maxUploadBytes,
    files: 1,
  },
  fileFilter: (_req, file, cb) => {
    const ext = path.extname(file.originalname || '').toLowerCase();
    if (!ALLOWED_EXTS.has(ext)) {
      const err = new Error(
        `Định dạng tệp "${ext || 'không xác định'}" không được hỗ trợ. Vui lòng chọn ảnh .png, .jpg, .tif hoặc .mat.`
      );
      err.status = 400;
      return cb(err);
    }
    cb(null, true);
  },
});

export function validateUploadedFile(file) {
  if (!file) return null;
  if (!file.buffer || file.buffer.length < 64) {
    const err = new Error('Tệp ảnh rỗng hoặc bị hỏng (kích thước quá nhỏ).');
    err.status = 400;
    throw err;
  }

  const ext = path.extname(file.originalname || '').toLowerCase();
  // Quick magic-byte check for PNG/JPEG to catch corrupted/renamed files
  if (ext === '.png') {
    const sig = file.buffer.subarray(0, 4);
    if (!(sig[0] === 0x89 && sig[1] === 0x50 && sig[2] === 0x4e && sig[3] === 0x47)) {
      const err = new Error('Tệp .png không hợp lệ hoặc bị hỏng header.');
      err.status = 400;
      throw err;
    }
  } else if (ext === '.jpg' || ext === '.jpeg') {
    if (!(file.buffer[0] === 0xff && file.buffer[1] === 0xd8)) {
      const err = new Error('Tệp .jpg không hợp lệ hoặc bị hỏng header.');
      err.status = 400;
      throw err;
    }
  }

  return ext;
}

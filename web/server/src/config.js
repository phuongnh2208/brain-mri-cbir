import dotenv from 'dotenv';
import path from 'path';
import { fileURLToPath } from 'url';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

export const CONFIG = {
  port: Number(process.env.PORT || 4000),
  modelMode: (process.env.MODEL_MODE || 'mock').toLowerCase(), // 'mock' | 'python'
  pythonApiUrl: (process.env.PYTHON_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, ''),
  samplesDir: path.resolve(__dirname, '../assets/samples'),
  disclaimer:
    'Hệ thống chỉ phục vụ mục đích học tập và nghiên cứu thực nghiệm, không dùng để chẩn đoán hoặc điều trị y khoa.',
  lowConfidenceThreshold: 0.7,
  noTumorGateProbThreshold: 0.85,
  noTumorGateAreaThreshold: 0.15,
  roiFallbackAreaThreshold: 0.1,
  maxUploadBytes: 20 * 1024 * 1024, // 20 MB
};

export const CLASS_META = {
  glioma: {
    key: 'glioma',
    labelVi: 'U thần kinh đệm (Glioma)',
    shortVi: 'Glioma',
    color: '#0ea5e9',
  },
  meningioma: {
    key: 'meningioma',
    labelVi: 'U màng não (Meningioma)',
    shortVi: 'Meningioma',
    color: '#6366f1',
  },
  pituitary: {
    key: 'pituitary',
    labelVi: 'U tuyến yên (Pituitary)',
    shortVi: 'Pituitary',
    color: '#14b8a6',
  },
  no_tumor: {
    key: 'no_tumor',
    labelVi: 'Không có khối u (No Tumor)',
    shortVi: 'No Tumor',
    color: '#10b981',
  },
};

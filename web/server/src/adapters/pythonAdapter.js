import fs from 'fs';
import path from 'path';
import { CONFIG } from '../config.js';
import { loadSampleCatalog } from './mockAdapter.js';

/**
 * Python FastAPI Inference Adapter (chờ gắn model thực tế ở Giai đoạn 5).
 * Khi bật MODEL_MODE=python trong .env, Node.js sẽ tự động forward request
 * sang dịch vụ FastAPI (web/backend) mà không cần sửa code Frontend React.
 */
export const pythonAdapter = {
  async getHealth() {
    const res = await fetch(`${CONFIG.pythonApiUrl}/health`, {
      signal: AbortSignal.timeout(5000),
    });
    if (!res.ok) {
      throw new Error(`Python AI service trả về mã lỗi HTTP ${res.status}`);
    }
    const data = await res.json();
    return {
      status: 'ok',
      mode: 'python',
      ...data,
      disclaimer: data.disclaimer || CONFIG.disclaimer,
    };
  },

  async predict({ file, sampleId, cbirMode = 'C', topK = 5, uniquePatients = true, datasetBranch = 'figshare' }) {
    const formData = new FormData();

    if (file) {
      const blob = new Blob([file.buffer], { type: file.mimetype || 'application/octet-stream' });
      formData.append('image', blob, file.originalname || 'query.png');
    } else if (sampleId) {
      const catalog = loadSampleCatalog();
      const sample = catalog.find((item) => item.id === sampleId);
      if (!sample) {
        const err = new Error(`Không tìm thấy ảnh mẫu "${sampleId}".`);
        err.status = 404;
        throw err;
      }
      const imgPath = path.join(CONFIG.samplesDir, 'images', `${sample.id}.png`);
      const buf = fs.readFileSync(imgPath);
      formData.append('image', new Blob([buf], { type: 'image/png' }), `${sample.id}.png`);
      formData.append('sample_id', sample.id);
    }

    formData.append('cbir_mode', cbirMode);
    formData.append('top_k', String(topK));
    formData.append('unique_patients', String(uniquePatients));
    formData.append('dataset_branch', datasetBranch);

    const res = await fetch(`${CONFIG.pythonApiUrl}/predict`, {
      method: 'POST',
      body: formData,
      signal: AbortSignal.timeout(30000),
    });

    if (!res.ok) {
      const detail = await res.text().catch(() => '');
      const err = new Error(`Lỗi suy luận từ Python AI Service (HTTP ${res.status}): ${detail}`);
      err.status = res.status >= 400 && res.status < 500 ? res.status : 502;
      throw err;
    }

    const data = await res.json();
    return {
      ...data,
      mode: 'python',
      disclaimer: data.disclaimer || CONFIG.disclaimer,
    };
  },
};

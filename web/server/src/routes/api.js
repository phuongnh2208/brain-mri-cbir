import express from 'express';
import { getModelAdapter } from '../adapters/index.js';
import { loadSampleCatalog } from '../adapters/mockAdapter.js';
import { CLASS_META, CONFIG } from '../config.js';
import { uploadMiddleware, validateUploadedFile } from '../middleware/upload.js';

export const apiRouter = express.Router();

apiRouter.get('/health', async (_req, res) => {
  try {
    const adapter = getModelAdapter();
    const health = await adapter.getHealth();
    res.json(health);
  } catch (err) {
    res.status(503).json({
      status: 'degraded',
      mode: CONFIG.modelMode,
      error: err.message || 'Không thể kết nối dịch vụ suy luận AI.',
      disclaimer: CONFIG.disclaimer,
    });
  }
});

apiRouter.get('/samples', (_req, res) => {
  const catalog = loadSampleCatalog();
  const quickSamples = catalog
    .filter((item) => item.is_quick_sample)
    .map((item) => ({
      id: item.id,
      patient_id: item.patient_id,
      class_label: item.class_label,
      label_vi: CLASS_META[item.class_label]?.labelVi || item.class_label,
      short_vi: CLASS_META[item.class_label]?.shortVi || item.class_label,
      source_dataset: item.source_dataset,
      plane: item.plane,
      tumor_area_pct: item.tumor_area_pct,
      image_url: item.image_url,
      tag:
        item.id === 'figshare_718'
          ? 'Độ tin cậy thấp (Demo)'
          : item.class_label === 'no_tumor'
            ? 'Không có u (Demo Gate)'
            : null,
    }));

  res.json({
    count: quickSamples.length,
    samples: quickSamples,
    disclaimer: CONFIG.disclaimer,
  });
});

apiRouter.post('/predict', (req, res, next) => {
  uploadMiddleware.single('image')(req, res, async (uploadErr) => {
    if (uploadErr) {
      const status = uploadErr.status || (uploadErr.code === 'LIMIT_FILE_SIZE' ? 413 : 400);
      const message =
        uploadErr.code === 'LIMIT_FILE_SIZE'
          ? 'Dung lượng tệp vượt quá giới hạn 20 MB.'
          : uploadErr.message;
      return res.status(status).json({ error: message, disclaimer: CONFIG.disclaimer });
    }

    try {
      const file = req.file || null;
      const sampleId = req.body?.sample_id ? String(req.body.sample_id).trim() : null;

      if (!file && !sampleId) {
        return res.status(400).json({
          error: 'Vui lòng tải lên một ảnh MRI hoặc chọn một ca mẫu để phân tích.',
          disclaimer: CONFIG.disclaimer,
        });
      }

      if (file) {
        validateUploadedFile(file);
      }

      const rawMode = String(req.body?.cbir_mode || 'C').toUpperCase();
      const cbirMode = ['A', 'B', 'C'].includes(rawMode) ? rawMode : 'C';

      const parsedTopK = Number(req.body?.top_k || 5);
      const topK = parsedTopK === 10 ? 10 : 5;

      const uniquePatients = String(req.body?.unique_patients ?? 'true') !== 'false';
      const datasetBranch =
        String(req.body?.dataset_branch || 'figshare') === 'brisc2025' ? 'brisc2025' : 'figshare';

      const adapter = getModelAdapter();
      const result = await adapter.predict({
        file,
        sampleId,
        cbirMode,
        topK,
        uniquePatients,
        datasetBranch,
      });

      return res.json(result);
    } catch (err) {
      return next(err);
    }
  });
});

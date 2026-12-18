import cors from 'cors';
import express from 'express';
import { CONFIG } from './config.js';
import { apiRouter } from './routes/api.js';

const app = express();

app.use(cors());
app.use(express.json({ limit: '2mb' }));

// Static sample MRI images and masks
app.use('/assets/samples', express.static(CONFIG.samplesDir, { maxAge: '1h' }));

app.use('/api', apiRouter);

// Global error handler
app.use((err, _req, res, _next) => {
  const status = err.status || 500;
  res.status(status).json({
    error: err.message || 'Đã xảy ra lỗi nội bộ máy chủ.',
    disclaimer: CONFIG.disclaimer,
  });
});

app.listen(CONFIG.port, () => {
  console.log(
    `[Brain MRI CBIR Server] Running at http://localhost:${CONFIG.port} (MODEL_MODE=${CONFIG.modelMode})`
  );
});

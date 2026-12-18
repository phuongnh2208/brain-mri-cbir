import { CONFIG } from '../config.js';
import { mockAdapter } from './mockAdapter.js';
import { pythonAdapter } from './pythonAdapter.js';

export function getModelAdapter() {
  if (CONFIG.modelMode === 'python') {
    return pythonAdapter;
  }
  return mockAdapter;
}

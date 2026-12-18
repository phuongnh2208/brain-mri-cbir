export async function fetchHealth() {
  const res = await fetch('/api/health');
  if (!res.ok) {
    throw new Error('Không thể kiểm tra trạng thái máy chủ.');
  }
  return res.json();
}

export async function fetchSamples() {
  const res = await fetch('/api/samples');
  if (!res.ok) {
    throw new Error('Không thể tải danh sách ảnh MRI mẫu.');
  }
  return res.json();
}

export async function runPredict({
  file,
  sampleId,
  cbirMode,
  topK,
  uniquePatients,
  datasetBranch,
}) {
  const formData = new FormData();
  if (file) {
    formData.append('image', file);
  } else if (sampleId) {
    formData.append('sample_id', sampleId);
  }
  formData.append('cbir_mode', cbirMode);
  formData.append('top_k', String(topK));
  formData.append('unique_patients', String(uniquePatients));
  formData.append('dataset_branch', datasetBranch);

  const res = await fetch('/api/predict', {
    method: 'POST',
    body: formData,
  });

  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `Yêu cầu phân tích thất bại (HTTP ${res.status}).`);
  }
  return data;
}

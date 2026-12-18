import React from 'react';

const MODE_NAMES = {
  A: 'Phương án A (Toàn ảnh 224×224)',
  B: 'Phương án B (Vùng khối u ROI +20%)',
  C: 'Phương án C (Kết hợp Hybrid)',
};

export function PrintReport({ result, disclaimer }) {
  if (!result) return null;

  const cls = result.classification;
  const seg = result.segmentation;
  const cbir = result.cbir;
  const lat = result.latency_ms;
  const printedAt = new Date().toLocaleString('vi-VN');

  return (
    <div className="hidden print:block bg-white text-gray-900">
      <div className="mx-auto max-w-[210mm] p-2">
        {/* Report Header */}
        <div className="flex items-start justify-between border-b-2 border-gray-900 pb-3">
          <div>
            <p className="font-mono text-[10px] font-semibold tracking-wider text-blue-800 uppercase">
              Brain MRI CBIR · Báo cáo Thực nghiệm
            </p>
            <h1 className="mt-0.5 text-lg font-bold tracking-tight text-gray-900">
              PHIẾU KẾT QUẢ PHÂN TÍCH &amp; TRUY XUẤT ẢNH MRI NÃO
            </h1>
            <p className="mt-0.5 text-[11px] text-gray-600">
              Hệ thống Phân lớp, Phân đoạn vùng khối u &amp; Truy xuất ca tương tự (CBIR)
            </p>
          </div>
          <div className="text-right font-mono text-[10px] leading-relaxed text-gray-600">
            <div>
              Mã phiên: <span className="font-semibold text-gray-900">{result.request_id}</span>
            </div>
            <div>Thời gian: {printedAt}</div>
            <div>
              Trạng thái:{' '}
              <span className="font-semibold text-gray-900">
                {result.mode === 'python' ? 'Live AI Model' : 'Mock Mode (Demo)'}
              </span>
            </div>
          </div>
        </div>

        {/* Section 1: Query Image + Classification & Segmentation */}
        <div className="mt-4 grid grid-cols-12 gap-4">
          {/* Left: Query Image */}
          <div className="col-span-4">
            <p className="mb-1.5 text-[11px] font-semibold text-gray-900 uppercase">
              1. Ảnh MRI đầu vào
            </p>
            <div className="overflow-hidden rounded-lg border border-gray-300 bg-black">
              <img
                src={result.query?.preview_url}
                alt={result.query?.filename}
                className="aspect-square w-full object-contain"
              />
            </div>
            <div className="mt-2 space-y-0.5 font-mono text-[10px] text-gray-600">
              <div className="truncate">Tệp: {result.query?.filename}</div>
              <div>
                Kích thước: {result.query?.width}×{result.query?.height} px
              </div>
              <div>
                Diện tích vùng u: <strong>{seg?.tumor_area_pct?.toFixed(2) ?? '0.00'}%</strong>
              </div>
              {seg?.no_tumor_gate_triggered && (
                <div className="font-semibold text-emerald-700">No-Tumor Gate: Đã kích hoạt</div>
              )}
            </div>
          </div>

          {/* Right: Classification & Latency */}
          <div className="col-span-8 space-y-3">
            <div>
              <p className="mb-1.5 text-[11px] font-semibold text-gray-900 uppercase">
                2. Kết quả Phân lớp (Tác vụ A) &amp; Phân đoạn (Tác vụ B)
              </p>
              <div className="rounded-lg border border-gray-300 bg-gray-50 p-3">
                <div className="flex items-center justify-between">
                  <div>
                    <p className="text-[10px] text-gray-500">Nhãn dự đoán hàng đầu</p>
                    <p className="text-sm font-bold text-gray-900">{cls?.predicted_label_vi}</p>
                  </div>
                  <div className="text-right">
                    <p className="text-[10px] text-gray-500">Độ tin cậy</p>
                    <p className="font-mono text-base font-bold text-blue-800">
                      {((cls?.confidence || 0) * 100).toFixed(1)}%
                    </p>
                  </div>
                </div>
                {cls?.low_confidence_warning && (
                  <p className="mt-2 rounded border border-amber-300 bg-amber-50 px-2 py-1 text-[10px] font-medium text-amber-900">
                    Cảnh báo: Độ tin cậy tối đa &lt; 70% — cần đối chiếu thêm bản đồ nhiệt XAI và
                    các ca tương tự.
                  </p>
                )}
              </div>
            </div>

            {/* Probability Table */}
            <table className="w-full border-collapse text-[11px]">
              <thead>
                <tr className="border-b border-gray-300 bg-gray-100 text-left text-[10px] text-gray-600 uppercase">
                  <th className="px-2.5 py-1.5">Lớp bệnh lý</th>
                  <th className="px-2.5 py-1.5 text-right">Xác suất (%)</th>
                </tr>
              </thead>
              <tbody>
                {cls?.probabilities?.map((p) => (
                  <tr key={p.class} className="border-b border-gray-200">
                    <td className="px-2.5 py-1.5 font-medium text-gray-800">{p.label_vi}</td>
                    <td className="px-2.5 py-1.5 text-right font-mono font-semibold text-gray-900">
                      {(p.prob * 100).toFixed(2)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>

            {/* Latency & Model */}
            <div className="grid grid-cols-2 gap-2 rounded-lg border border-gray-200 bg-gray-50 p-2.5 text-[10px] text-gray-700">
              <div>
                <span className="font-semibold text-gray-900">Mô hình:</span>{' '}
                {result.model_info?.classifier} / {result.model_info?.segmenter}
              </div>
              <div className="text-right font-mono">
                Độ trễ: <strong>{lat?.total} ms</strong> (Seg {lat?.segmentation} · Emb{' '}
                {lat?.embedding} · FAISS {lat?.faiss_search})
              </div>
            </div>
          </div>
        </div>

        {/* Section 3: Top-K CBIR */}
        <div className="mt-5">
          <div className="mb-2 flex items-center justify-between">
            <p className="text-[11px] font-semibold text-gray-900 uppercase">
              3. Kết quả Truy xuất Top-{cbir?.results?.length} Ca MRI Tương tự (Tác vụ C)
            </p>
            <p className="font-mono text-[10px] text-gray-600">
              {MODE_NAMES[cbir?.effective_mode]} ·{' '}
              {cbir?.unique_patients ? 'Unique PID' : 'Tất cả lát cắt'}
            </p>
          </div>

          {cbir?.fallback_triggered && (
            <p className="mb-2 rounded border border-amber-300 bg-amber-50 px-2.5 py-1.5 text-[10px] text-amber-900">
              <strong>Lưu ý Fallback:</strong> {cbir.fallback_reason}
            </p>
          )}

          {/* Top 5 Thumbnails Row */}
          <div className="mb-3 grid grid-cols-5 gap-2">
            {cbir?.results?.slice(0, 5).map((item) => (
              <div
                key={`thumb-${item.image_id}`}
                className="overflow-hidden rounded border border-gray-300"
              >
                <img
                  src={item.image_url}
                  alt={item.image_id}
                  className="aspect-square w-full bg-black object-cover"
                />
                <div className="bg-gray-50 px-1.5 py-1 text-[9.5px]">
                  <div className="flex justify-between font-mono font-semibold text-gray-900">
                    <span>#{item.rank}</span>
                    <span>{(item.similarity * 100).toFixed(1)}%</span>
                  </div>
                  <div className="truncate text-gray-700">{item.short_vi}</div>
                </div>
              </div>
            ))}
          </div>

          {/* Detailed CBIR Table */}
          <table className="w-full border-collapse text-[10.5px]">
            <thead>
              <tr className="border-y border-gray-300 bg-gray-100 text-left text-[9.5px] text-gray-600 uppercase">
                <th className="px-2 py-1.5">Hạng</th>
                <th className="px-2 py-1.5">Mã bệnh nhân (PID)</th>
                <th className="px-2 py-1.5">Nhãn chuẩn</th>
                <th className="px-2 py-1.5">Nguồn</th>
                <th className="px-2 py-1.5 text-right">Toàn ảnh (A)</th>
                <th className="px-2 py-1.5 text-right">ROI (B)</th>
                <th className="px-2 py-1.5 text-right">Xếp hạng</th>
                <th className="px-2 py-1.5 text-right">Vùng u (%)</th>
              </tr>
            </thead>
            <tbody>
              {cbir?.results?.map((item) => (
                <tr key={item.image_id} className="border-b border-gray-200">
                  <td className="px-2 py-1.5 font-mono font-semibold">#{item.rank}</td>
                  <td className="px-2 py-1.5 font-mono">{item.patient_id}</td>
                  <td className="px-2 py-1.5 font-medium">{item.class_label_vi}</td>
                  <td className="px-2 py-1.5 uppercase">{item.source_dataset}</td>
                  <td className="px-2 py-1.5 text-right font-mono">
                    {(item.similarity_whole * 100).toFixed(1)}%
                  </td>
                  <td className="px-2 py-1.5 text-right font-mono">
                    {(item.similarity_roi * 100).toFixed(1)}%
                  </td>
                  <td className="px-2 py-1.5 text-right font-mono font-bold text-blue-800">
                    {(item.similarity * 100).toFixed(1)}%
                  </td>
                  <td className="px-2 py-1.5 text-right font-mono">
                    {item.tumor_area_pct?.toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        {/* Mandatory Footer Disclaimer */}
        <div className="mt-5 rounded-lg border border-gray-300 bg-gray-50 px-3 py-2 text-center text-[10px] font-medium text-gray-700">
          <strong>Khuyến cáo y khoa bắt buộc:</strong> {disclaimer}
        </div>
      </div>
    </div>
  );
}

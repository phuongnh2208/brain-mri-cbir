import React, { useRef, useState } from 'react';
import { motion } from 'framer-motion';
import {
  ArrowRight,
  CircleNotch,
  Image as ImageIcon,
  SlidersHorizontal,
  UploadSimple,
  Users,
  Warning,
  X,
} from '@phosphor-icons/react';

const CBIR_MODES = [
  { id: 'A', title: 'A · Toàn ảnh', subtitle: 'Đặc trưng toàn lát cắt 224×224' },
  { id: 'B', title: 'B · Vùng u ROI', subtitle: 'Khung bao khối u mở rộng +20%' },
  { id: 'C', title: 'C · Hybrid', subtitle: 'Hợp nhất Toàn ảnh + Vùng u ROI' },
];

function getEdgeCaseReason(sample) {
  if (!sample?.tag) return null;
  if (sample.class_label === 'no_tumor') {
    return 'Ca biên (Không có u): Kiểm thử cổng No-Tumor Gate và cơ chế tự động Fallback từ Phương án B về A.';
  }
  return 'Ca biên (Độ tin cậy thấp < 70%): Kiểm thử cảnh báo phân lớp và hỗ trợ đối chiếu Grad-CAM++.';
}

export function QueryPanel({
  samples,
  selectedFile,
  filePreview,
  selectedSampleId,
  cbirMode,
  topK,
  uniquePatients,
  datasetBranch,
  loading,
  onSelectFile,
  onClearFile,
  onSelectSample,
  onChangeCbirMode,
  onChangeTopK,
  onChangeUniquePatients,
  onChangeDatasetBranch,
  onAnalyze,
}) {
  const inputRef = useRef(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) onSelectFile(file);
  };

  const selectedSample = !selectedFile
    ? samples.find((s) => s.id === selectedSampleId) || null
    : null;
  const selectedEdgeReason = getEdgeCaseReason(selectedSample);
  const canAnalyze = Boolean(selectedFile || selectedSampleId) && !loading;

  return (
    <div className="space-y-3.5">
      {/* Section 1: Input Image + Compact 6-Col Sample Strip */}
      <motion.section
        initial={{ opacity: 0, y: 6 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
        className="rounded-xl border border-gray-200 bg-white p-3.5"
      >
        <div className="mb-2.5 flex items-center justify-between">
          <div className="flex items-center gap-1.5 text-gray-900">
            <ImageIcon size={15} weight="duotone" className="text-blue-700" />
            <h2 className="text-[12.5px] font-semibold">1. Ảnh MRI đầu vào</h2>
          </div>
          <span className="font-mono text-[10px] text-gray-400">PNG · JPG · TIF · MAT</span>
        </div>

        {/* Compact Dropzone */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          onClick={() => inputRef.current?.click()}
          className={`cursor-pointer rounded-lg border border-dashed px-3 py-2.5 transition-colors duration-150 ${
            isDragging
              ? 'border-blue-600 bg-blue-50/50'
              : selectedFile
                ? 'border-blue-300 bg-blue-50/25'
                : 'border-gray-300 bg-gray-50/70 hover:border-gray-400 hover:bg-gray-50'
          }`}
        >
          <input
            ref={inputRef}
            type="file"
            accept=".png,.jpg,.jpeg,.tif,.tiff,.mat"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onSelectFile(f);
              e.target.value = '';
            }}
          />

          {selectedFile ? (
            <div className="flex items-center gap-2.5 text-left">
              <div className="h-10 w-10 shrink-0 overflow-hidden rounded bg-black ring-1 ring-gray-200">
                {filePreview ? (
                  <img
                    src={filePreview}
                    alt="MRI preview"
                    className="h-full w-full object-cover"
                  />
                ) : (
                  <div className="flex h-full w-full items-center justify-center font-mono text-[9px] text-gray-400">
                    MAT
                  </div>
                )}
              </div>
              <div className="min-w-0 flex-1">
                <p className="truncate text-xs font-medium text-gray-900">{selectedFile.name}</p>
                <p className="font-mono text-[10.5px] text-gray-500 tabular-nums">
                  {(selectedFile.size / 1024).toFixed(1)} KB
                </p>
              </div>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  onClearFile();
                }}
                className="rounded p-1 text-gray-400 transition-colors hover:bg-gray-200/70 hover:text-gray-700"
                title="Bỏ chọn tệp"
              >
                <X size={14} />
              </button>
            </div>
          ) : (
            <div className="flex items-center justify-center gap-2 py-0.5 text-center">
              <UploadSimple size={16} weight="regular" className="shrink-0 text-gray-500" />
              <p className="text-xs text-gray-600">
                Kéo thả ảnh hoặc{' '}
                <span className="font-medium text-blue-700 underline underline-offset-2">
                  chọn tệp
                </span>
              </p>
            </div>
          )}
        </div>

        {/* Compact 6-Column Sample Strip */}
        <div className="mt-3">
          <div className="mb-1.5 flex items-center justify-between">
            <span className="text-[11px] font-medium text-gray-600">Ca MRI mẫu (chọn nhanh)</span>
            <span className="inline-flex items-center gap-1 text-[10px] font-medium text-amber-700">
              <Warning size={11} weight="fill" className="text-amber-500" />= Ca biên
            </span>
          </div>

          <div className="grid grid-cols-6 gap-1.5">
            {samples.map((s) => {
              const active = !selectedFile && selectedSampleId === s.id;
              const isEdge = Boolean(s.tag);
              const edgeReason = getEdgeCaseReason(s);
              const tooltipText = isEdge
                ? `${s.short_vi} (${s.patient_id}) — ${edgeReason}`
                : `${s.short_vi} (${s.patient_id})`;

              return (
                <button
                  key={s.id}
                  type="button"
                  title={tooltipText}
                  onClick={() => onSelectSample(s)}
                  className={`group relative aspect-square overflow-hidden rounded-md border bg-black transition-all duration-150 ${
                    active
                      ? 'border-blue-700 ring-2 ring-blue-700/30'
                      : isEdge
                        ? 'border-amber-400 hover:border-amber-500'
                        : 'border-gray-200 hover:border-gray-400'
                  }`}
                >
                  <img
                    src={s.image_url}
                    alt={s.short_vi}
                    className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-105"
                    loading="lazy"
                  />
                  {/* High-contrast Edge-Case Marker */}
                  {isEdge && (
                    <span className="absolute top-0.5 right-0.5 flex h-4 w-4 items-center justify-center rounded-sm bg-amber-500 text-white shadow-xs">
                      <Warning size={10} weight="fill" />
                    </span>
                  )}
                  {/* Short class micro-label */}
                  <span className="absolute inset-x-0 bottom-0 truncate bg-black/75 px-0.5 py-0.5 text-center text-[8.5px] font-medium text-white">
                    {s.short_vi}
                  </span>
                </button>
              );
            })}
          </div>

          {/* Selected Sample Context Line + Edge-Case Explanation */}
          {selectedSample && (
            <div
              className={`mt-2 rounded-md border px-2.5 py-1.5 text-[11px] ${
                selectedEdgeReason
                  ? 'border-amber-200 bg-amber-50 text-amber-900'
                  : 'border-gray-100 bg-gray-50 text-gray-700'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="truncate font-semibold">
                  {selectedSample.label_vi}
                </span>
                <span className="shrink-0 font-mono text-[10px] opacity-75">
                  {selectedSample.patient_id}
                </span>
              </div>
              {selectedEdgeReason && (
                <p className="mt-0.5 flex items-start gap-1 text-[10.5px] leading-snug text-amber-800">
                  <Warning size={12} weight="fill" className="mt-0.5 shrink-0 text-amber-600" />
                  <span>{selectedEdgeReason}</span>
                </p>
              )}
            </div>
          )}
        </div>
      </motion.section>

      {/* Section 2: CBIR Parameters */}
      <motion.section
        initial={{ opacity: 0, y: 6 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.25, delay: 0.04, ease: [0.22, 1, 0.36, 1] }}
        className="rounded-xl border border-gray-200 bg-white p-3.5"
      >
        <div className="mb-2.5 flex items-center gap-1.5 text-gray-900">
          <SlidersHorizontal size={15} weight="duotone" className="text-blue-700" />
          <h2 className="text-[12.5px] font-semibold">2. Tham số truy xuất</h2>
        </div>

        {/* Retrieval Modes */}
        <div className="space-y-1.5">
          {CBIR_MODES.map((m) => {
            const active = cbirMode === m.id;
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => onChangeCbirMode(m.id)}
                className={`flex w-full items-center justify-between rounded-lg border px-2.5 py-1.5 text-left transition-colors duration-150 ${
                  active
                    ? 'border-blue-700 bg-blue-50/40'
                    : 'border-gray-200 bg-white hover:border-gray-300 hover:bg-gray-50/60'
                }`}
              >
                <div className="min-w-0">
                  <div className={`text-xs font-semibold ${active ? 'text-blue-900' : 'text-gray-800'}`}>
                    {m.title}
                  </div>
                  <div className="truncate text-[10.5px] text-gray-500">{m.subtitle}</div>
                </div>
                <span
                  className={`ml-2 flex h-3.5 w-3.5 shrink-0 items-center justify-center rounded-full border transition-colors ${
                    active ? 'border-blue-700 bg-blue-700' : 'border-gray-300 bg-white'
                  }`}
                >
                  {active && <span className="h-1.5 w-1.5 rounded-full bg-white" />}
                </span>
              </button>
            );
          })}
        </div>

        {/* Top-K & Branch */}
        <div className="mt-3 grid grid-cols-2 gap-2">
          <div>
            <label className="mb-1 block text-[11px] font-medium text-gray-600">Top-K</label>
            <div className="grid grid-cols-2 rounded-lg border border-gray-200 bg-gray-100/80 p-0.5">
              {[5, 10].map((k) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => onChangeTopK(k)}
                  className={`relative rounded-md py-1 text-xs font-medium transition-colors ${
                    topK === k ? 'text-gray-900' : 'text-gray-500 hover:text-gray-700'
                  }`}
                >
                  {topK === k && (
                    <motion.span
                      layoutId="topKSegmented"
                      transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
                      className="absolute inset-0 rounded-md bg-white shadow-xs"
                    />
                  )}
                  <span className="relative z-10 tabular-nums">Top-{k}</span>
                </button>
              ))}
            </div>
          </div>

          <div>
            <label className="mb-1 block text-[11px] font-medium text-gray-600">Nhánh dữ liệu</label>
            <select
              value={datasetBranch}
              onChange={(e) => onChangeDatasetBranch(e.target.value)}
              className="w-full rounded-lg border border-gray-200 bg-white px-2 py-1.5 text-xs font-medium text-gray-800 outline-none transition focus:border-blue-600 focus:ring-2 focus:ring-blue-600/15"
            >
              <option value="figshare">Figshare (3 lớp)</option>
              <option value="brisc2025">BRISC (4 lớp)</option>
            </select>
          </div>
        </div>

        {/* Unique Patients Toggle */}
        <div className="mt-3 flex items-center justify-between rounded-lg border border-gray-200 bg-gray-50/60 px-2.5 py-2">
          <div className="flex items-center gap-2">
            <Users size={14} weight="regular" className="text-gray-500" />
            <div>
              <p className="text-[11.5px] font-medium text-gray-800">Lọc bệnh nhân (PID)</p>
              <p className="text-[10px] text-gray-500">1 lát cắt đại diện / PID</p>
            </div>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={uniquePatients}
            onClick={() => onChangeUniquePatients(!uniquePatients)}
            className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer items-center rounded-full transition-colors duration-200 ${
              uniquePatients ? 'bg-blue-700' : 'bg-gray-300'
            }`}
          >
            <motion.span
              layout
              transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
              className={`inline-block h-3.5 w-3.5 rounded-full bg-white shadow-xs ${
                uniquePatients ? 'translate-x-[18px]' : 'translate-x-[3px]'
              }`}
            />
          </button>
        </div>

        {/* Primary Analyze CTA */}
        <motion.button
          type="button"
          whileTap={canAnalyze ? { scale: 0.985 } : undefined}
          disabled={!canAnalyze}
          onClick={onAnalyze}
          className={`mt-3.5 flex w-full items-center justify-center gap-2 rounded-lg px-4 py-2.5 text-xs font-semibold text-white transition-colors duration-150 ${
            canAnalyze
              ? 'bg-blue-700 hover:bg-blue-800'
              : 'cursor-not-allowed bg-gray-300 text-gray-500'
          }`}
        >
          {loading ? (
            <>
              <CircleNotch size={15} className="animate-spin" />
              Đang xử lý ảnh MRI...
            </>
          ) : (
            <>
              Phân tích &amp; Truy xuất Top-{topK}
              <ArrowRight size={14} weight="bold" />
            </>
          )}
        </motion.button>
      </motion.section>
    </div>
  );
}

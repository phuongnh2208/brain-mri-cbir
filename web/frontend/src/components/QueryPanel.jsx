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
  { id: 'A', title: 'Toàn ảnh', subtitle: 'Đặc trưng toàn lát cắt 224×224' },
  { id: 'B', title: 'Vùng u ROI', subtitle: 'Khung bao khối u mở rộng +20%' },
  { id: 'C', title: 'Hybrid', subtitle: 'Hợp nhất Toàn ảnh + Vùng u ROI' },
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
    <div className="space-y-4">
      {/* Section 1: Input Image + Compact 6-Col Sample Strip */}
      <motion.section
        initial={{ opacity: 0, y: 6 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
        className="studio-card overflow-hidden"
      >
        {/* Sky Pastel Color-Blocked Header */}
        <div className="flex items-center justify-between border-b-[1.5px] border-navy/12 bg-sky-pastel/55 px-3.5 py-2.5">
          <div className="flex items-center gap-2 text-navy">
            <span className="flex h-5 w-5 items-center justify-center rounded-md bg-navy font-mono text-[10px] font-bold text-cream">
              01
            </span>
            <ImageIcon size={15} weight="duotone" className="text-navy" />
            <h2 className="text-[12.5px] font-bold tracking-tight">Ảnh MRI đầu vào</h2>
          </div>
          <span className="rounded-md border border-navy/15 bg-cream/90 px-1.5 py-0.5 font-mono text-[9.5px] font-semibold text-navy-muted">
            PNG · JPG · TIF · MAT
          </span>
        </div>

        <div className="p-3.5">
          {/* Interactive Tactile Dropzone */}
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
            onClick={() => inputRef.current?.click()}
            className={`cursor-pointer rounded-xl border-[1.5px] border-dashed px-3 py-3 transition-all duration-150 ${
              isDragging
                ? 'border-coral bg-coral-soft/65'
                : selectedFile
                  ? 'border-navy/35 bg-sky-soft/75'
                  : 'border-navy/25 bg-cream/85 hover:border-coral hover:bg-coral-soft/30'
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
                <div className="h-11 w-11 shrink-0 overflow-hidden rounded-lg border-[1.5px] border-navy/25 bg-navy">
                  {filePreview ? (
                    <img
                      src={filePreview}
                      alt="MRI preview"
                      className="h-full w-full object-cover"
                    />
                  ) : (
                    <div className="flex h-full w-full items-center justify-center font-mono text-[9px] font-semibold text-cream">
                      MAT
                    </div>
                  )}
                </div>
                <div className="min-w-0 flex-1">
                  <p className="truncate text-xs font-bold text-navy">{selectedFile.name}</p>
                  <p className="font-mono text-[10.5px] text-navy-muted tabular-nums">
                    {(selectedFile.size / 1024).toFixed(1)} KB · Sẵn sàng phân tích
                  </p>
                </div>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    onClearFile();
                  }}
                  className="rounded-md border border-navy/15 bg-white p-1 text-navy-muted transition-colors hover:border-coral hover:bg-coral-soft hover:text-coral"
                  title="Bỏ chọn tệp"
                >
                  <X size={14} weight="bold" />
                </button>
              </div>
            ) : (
              <div className="flex items-center justify-center gap-2.5 py-0.5 text-center">
                <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-navy/15 bg-white text-coral">
                  <UploadSimple size={15} weight="bold" />
                </div>
                <p className="text-xs text-navy">
                  Kéo thả ảnh hoặc{' '}
                  <span className="font-bold text-coral underline decoration-coral/60 underline-offset-2">
                    chọn tệp từ máy
                  </span>
                </p>
              </div>
            )}
          </div>

          {/* Compact 6-Column Sample Strip */}
          <div className="mt-3.5">
            <div className="mb-2 flex items-center justify-between">
              <span className="text-[11px] font-semibold text-navy">Ca MRI mẫu (chọn nhanh)</span>
              <span className="inline-flex items-center gap-1 rounded-full border border-navy/15 bg-marigold/55 px-2 py-0.5 text-[10px] font-semibold text-navy">
                <Warning size={11} weight="fill" className="text-coral" />
                Ca biên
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
                    className={`group relative aspect-square overflow-hidden rounded-lg border-[1.5px] bg-navy transition-all duration-150 ${
                      active
                        ? 'border-coral ring-2 ring-coral/35 -translate-y-0.5'
                        : isEdge
                          ? 'border-marigold hover:border-coral'
                          : 'border-navy/20 hover:border-navy/60'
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
                      <span className="absolute top-0.5 right-0.5 flex h-4 w-4 items-center justify-center rounded-sm border border-navy/25 bg-marigold text-navy shadow-xs">
                        <Warning size={10} weight="fill" />
                      </span>
                    )}
                    {/* Short class micro-label */}
                    <span
                      className={`absolute inset-x-0 bottom-0 truncate px-0.5 py-0.5 text-center text-[8.5px] font-semibold ${
                        active ? 'bg-coral text-cream' : 'bg-navy/85 text-cream'
                      }`}
                    >
                      {s.short_vi}
                    </span>
                  </button>
                );
              })}
            </div>

            {/* Selected Sample Context Line + Edge-Case Explanation */}
            {selectedSample && (
              <div
                className={`mt-2.5 rounded-xl border-[1.5px] px-2.5 py-2 text-[11px] ${
                  selectedEdgeReason
                    ? 'border-marigold bg-marigold-soft text-navy'
                    : 'border-sky-pastel bg-sky-soft/75 text-navy'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="truncate font-bold">{selectedSample.label_vi}</span>
                  <span className="shrink-0 rounded bg-white/80 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-navy">
                    {selectedSample.patient_id}
                  </span>
                </div>
                {selectedEdgeReason && (
                  <p className="mt-1 flex items-start gap-1.5 text-[10.5px] leading-snug text-navy/90">
                    <Warning size={13} weight="fill" className="mt-0.5 shrink-0 text-coral" />
                    <span>{selectedEdgeReason}</span>
                  </p>
                )}
              </div>
            )}
          </div>
        </div>
      </motion.section>

      {/* Section 2: CBIR Parameters */}
      <motion.section
        initial={{ opacity: 0, y: 6 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.25, delay: 0.04, ease: [0.22, 1, 0.36, 1] }}
        className="studio-card overflow-hidden"
      >
        {/* Marigold Warm Header */}
        <div className="flex items-center justify-between border-b-[1.5px] border-navy/12 bg-marigold/45 px-3.5 py-2.5">
          <div className="flex items-center gap-2 text-navy">
            <span className="flex h-5 w-5 items-center justify-center rounded-md bg-navy font-mono text-[10px] font-bold text-cream">
              02
            </span>
            <SlidersHorizontal size={15} weight="duotone" className="text-navy" />
            <h2 className="text-[12.5px] font-bold tracking-tight">Tham số truy xuất</h2>
          </div>
          <span className="font-mono text-[10px] font-semibold text-navy-muted">FAISS IP</span>
        </div>

        <div className="p-3.5">
          {/* Retrieval Modes */}
          <div className="space-y-1.5">
            {CBIR_MODES.map((m) => {
              const active = cbirMode === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => onChangeCbirMode(m.id)}
                  className={`flex w-full items-center justify-between rounded-xl border-[1.5px] px-2.5 py-2 text-left transition-all duration-150 ${
                    active
                      ? 'border-navy bg-coral-soft/75 shadow-[0_2px_0_0_rgba(41,62,80,0.14)]'
                      : 'border-navy/15 bg-cream/60 hover:border-navy/35 hover:bg-cream-subtle/70'
                  }`}
                >
                  <div className="flex min-w-0 items-center gap-2.5">
                    <span
                      className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-lg border font-mono text-xs font-bold ${
                        active
                          ? 'border-navy bg-coral text-cream'
                          : 'border-navy/20 bg-white text-navy'
                      }`}
                    >
                      {m.id}
                    </span>
                    <div className="min-w-0">
                      <div className="text-xs font-bold text-navy">{m.title}</div>
                      <div className="truncate text-[10.5px] text-navy-muted">{m.subtitle}</div>
                    </div>
                  </div>
                  <span
                    className={`ml-2 flex h-4 w-4 shrink-0 items-center justify-center rounded-full border-[1.5px] transition-colors ${
                      active ? 'border-navy bg-coral' : 'border-navy/25 bg-white'
                    }`}
                  >
                    {active && <span className="h-1.5 w-1.5 rounded-full bg-cream" />}
                  </span>
                </button>
              );
            })}
          </div>

          {/* Top-K & Branch */}
          <div className="mt-3.5 grid grid-cols-2 gap-2.5">
            <div>
              <label className="mb-1 block text-[11px] font-semibold text-navy">Số ca Top-K</label>
              <div className="grid grid-cols-2 rounded-xl border-[1.5px] border-navy/18 bg-cream-subtle p-0.5">
                {[5, 10].map((k) => (
                  <button
                    key={k}
                    type="button"
                    onClick={() => onChangeTopK(k)}
                    className={`relative rounded-lg py-1 text-xs font-semibold transition-colors ${
                      topK === k ? 'text-cream' : 'text-navy-muted hover:text-navy'
                    }`}
                  >
                    {topK === k && (
                      <motion.span
                        layoutId="topKSegmented"
                        transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
                        className="absolute inset-0 rounded-lg bg-navy shadow-xs"
                      />
                    )}
                    <span className="relative z-10 tabular-nums">Top-{k}</span>
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label className="mb-1 block text-[11px] font-semibold text-navy">Nhánh dữ liệu</label>
              <select
                value={datasetBranch}
                onChange={(e) => onChangeDatasetBranch(e.target.value)}
                className="w-full rounded-xl border-[1.5px] border-navy/18 bg-cream/70 px-2.5 py-1.5 text-xs font-semibold text-navy outline-none transition focus:border-coral focus:bg-white focus:ring-2 focus:ring-coral/15"
              >
                <option value="figshare">Figshare (3 lớp)</option>
                <option value="brisc2025">BRISC (4 lớp)</option>
              </select>
            </div>
          </div>

          {/* Unique Patients Toggle */}
          <div className="mt-3 flex items-center justify-between rounded-xl border-[1.5px] border-navy/15 bg-sage-soft/65 px-3 py-2">
            <div className="flex items-center gap-2">
              <div className="flex h-6 w-6 items-center justify-center rounded-md border border-navy/15 bg-sage/60 text-navy">
                <Users size={13} weight="bold" />
              </div>
              <div>
                <p className="text-[11.5px] font-bold text-navy">Lọc bệnh nhân (PID)</p>
                <p className="text-[10px] text-navy-muted">1 lát cắt đại diện / PID</p>
              </div>
            </div>
            <button
              type="button"
              role="switch"
              aria-checked={uniquePatients}
              onClick={() => onChangeUniquePatients(!uniquePatients)}
              className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer items-center rounded-full border border-navy/25 transition-colors duration-200 ${
                uniquePatients ? 'bg-navy' : 'bg-cream-subtle'
              }`}
            >
              <motion.span
                layout
                transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
                className={`inline-block h-3.5 w-3.5 rounded-full shadow-xs ${
                  uniquePatients ? 'translate-x-[17px] bg-sage' : 'translate-x-[2px] bg-navy/45'
                }`}
              />
            </button>
          </div>

          {/* Primary Coral-Red Analyze CTA */}
          <motion.button
            type="button"
            whileTap={canAnalyze ? { scale: 0.985 } : undefined}
            disabled={!canAnalyze}
            onClick={onAnalyze}
            className={`mt-4 flex w-full items-center justify-center gap-2 rounded-xl px-4 py-2.5 text-xs font-bold ${
              canAnalyze
                ? 'studio-btn-primary cursor-pointer'
                : 'cursor-not-allowed border-[1.5px] border-navy/15 bg-cream-subtle text-navy-muted'
            }`}
          >
            {loading ? (
              <>
                <CircleNotch size={16} weight="bold" className="animate-spin" />
                Đang xử lý ảnh MRI...
              </>
            ) : (
              <>
                Phân tích &amp; Truy xuất Top-{topK}
                <ArrowRight size={15} weight="bold" />
              </>
            )}
          </motion.button>
        </div>
      </motion.section>
    </div>
  );
}

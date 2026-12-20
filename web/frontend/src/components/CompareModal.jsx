import React, { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  ArrowsLeftRight,
  FileText,
  Info,
  LockSimple,
  Stack,
  Stethoscope,
  User,
  X,
} from '@phosphor-icons/react';

function MiniMriCanvas({ imageUrl, maskUrl, showMask, tint = [217, 78, 65] }) {
  const ref = useRef(null);

  useEffect(() => {
    const canvas = ref.current;
    if (!canvas || !imageUrl) return;
    let cancelled = false;
    const size = 400;
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext('2d');

    const loadImg = (src) =>
      new Promise((resolve, reject) => {
        const img = new Image();
        img.crossOrigin = 'anonymous';
        img.onload = () => resolve(img);
        img.onerror = reject;
        img.src = src;
      });

    async function draw() {
      try {
        const base = await loadImg(imageUrl);
        if (cancelled) return;
        ctx.clearRect(0, 0, size, size);
        ctx.drawImage(base, 0, 0, size, size);

        if (showMask && maskUrl) {
          const mImg = await loadImg(maskUrl);
          if (cancelled) return;
          const off = document.createElement('canvas');
          off.width = size;
          off.height = size;
          const octx = off.getContext('2d');
          octx.drawImage(mImg, 0, 0, size, size);
          const data = octx.getImageData(0, 0, size, size);
          const d = data.data;
          for (let i = 0; i < d.length; i += 4) {
            if (d[i] > 127) {
              d[i] = tint[0];
              d[i + 1] = tint[1];
              d[i + 2] = tint[2];
              d[i + 3] = 135;
            } else {
              d[i + 3] = 0;
            }
          }
          octx.putImageData(data, 0, 0);
          ctx.drawImage(off, 0, 0);
        }
      } catch {
        // ignore
      }
    }

    draw();
    return () => {
      cancelled = true;
    };
  }, [imageUrl, maskUrl, showMask, tint]);

  return (
    <canvas
      ref={ref}
      className="aspect-square w-full rounded-xl border-[1.5px] border-navy bg-[#0E161E] object-contain"
    />
  );
}

const MODAL_TABS = [
  { id: 'compare', label: 'Đối chiếu hình ảnh', icon: ArrowsLeftRight },
  { id: 'clinical', label: 'Hồ sơ lâm sàng (Demo)', icon: FileText },
];

export function CompareModal({ result, match, onClose }) {
  const [showMasks, setShowMasks] = useState(true);
  const [activeTab, setActiveTab] = useState('compare');

  useEffect(() => {
    setActiveTab('compare');
  }, [match?.image_id]);

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  const record = match?.clinical_record;

  return (
    <AnimatePresence>
      {match && result && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.18 }}
          onClick={onClose}
          className="fixed inset-0 z-50 flex items-center justify-center bg-navy/55 p-4 backdrop-blur-xs"
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.96, y: 10 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.97, y: 8 }}
            transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
            onClick={(e) => e.stopPropagation()}
            className="flex max-h-[90vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border-2 border-navy bg-cream shadow-2xl"
          >
            {/* Header */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b-[1.5px] border-navy/15 bg-sky-pastel/50 px-5 py-3.5">
              <div className="flex items-center gap-2.5">
                <span className="rounded-lg border border-navy/25 bg-coral px-2 py-1 font-mono text-xs font-bold text-cream tabular-nums">
                  #{match.rank} · {(match.similarity * 100).toFixed(1)}%
                </span>
                <div>
                  <h3 className="text-sm font-bold text-navy">
                    Đối chiếu Ca MRI Tương tự
                  </h3>
                  <p className="font-mono text-[11px] font-medium text-navy-muted">
                    PID: {match.patient_id} · {match.class_label_vi}
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-2">
                {activeTab === 'compare' && (
                  <button
                    type="button"
                    onClick={() => setShowMasks((v) => !v)}
                    className={`inline-flex items-center gap-1.5 rounded-lg border-[1.5px] px-2.5 py-1.5 text-xs font-bold transition-colors ${
                      showMasks
                        ? 'border-navy/35 bg-marigold/80 text-navy'
                        : 'border-navy/20 bg-white text-navy-muted hover:text-navy'
                    }`}
                  >
                    <Stack size={14} weight="bold" />
                    {showMasks ? 'Đang hiện Mask' : 'Ẩn Mask'}
                  </button>
                )}
                <button
                  type="button"
                  onClick={onClose}
                  className="rounded-lg border border-navy/15 bg-white p-1.5 text-navy-muted transition-colors hover:border-coral hover:bg-coral-soft hover:text-coral"
                >
                  <X size={18} weight="bold" />
                </button>
              </div>
            </div>

            {/* Segmented Tab Bar */}
            <div className="border-b-[1.5px] border-navy/12 bg-cream-subtle/80 px-5 py-2.5">
              <div className="inline-flex rounded-xl border-[1.5px] border-navy/18 bg-white p-0.5">
                {MODAL_TABS.map(({ id, label, icon: Icon }) => {
                  const active = activeTab === id;
                  return (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setActiveTab(id)}
                      className={`relative flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-bold transition-colors ${
                        active ? 'text-cream' : 'text-navy-muted hover:text-navy'
                      }`}
                    >
                      {active && (
                        <motion.span
                          layoutId="compareModalTab"
                          transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
                          className="absolute inset-0 rounded-lg bg-navy shadow-xs"
                        />
                      )}
                      <Icon size={14} weight={active ? 'bold' : 'regular'} className="relative z-10" />
                      <span className="relative z-10">{label}</span>
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Scrollable Body */}
            <div className="flex-1 overflow-y-auto">
              <AnimatePresence mode="wait">
                {activeTab === 'compare' ? (
                  <motion.div
                    key="tab-compare"
                    initial={{ opacity: 0, y: 4 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -4 }}
                    transition={{ duration: 0.16 }}
                  >
                    <div className="grid grid-cols-1 gap-5 p-5 sm:grid-cols-2">
                      {/* Left: Query Image (Coral Mask) */}
                      <div>
                        <div className="mb-2 flex items-center justify-between">
                          <span className="inline-flex items-center gap-1.5 text-xs font-bold text-navy">
                            <span className="h-2.5 w-2.5 rounded-full border border-navy/30 bg-coral" />
                            Ảnh Truy vấn (Query)
                          </span>
                          <span className="rounded bg-coral-soft px-1.5 py-0.5 font-mono text-[10.5px] font-bold text-coral tabular-nums">
                            Vùng u: {result.segmentation?.tumor_area_pct?.toFixed(2)}%
                          </span>
                        </div>
                        <MiniMriCanvas
                          imageUrl={result.query?.preview_url}
                          maskUrl={result.segmentation?.mask_url}
                          showMask={showMasks}
                          tint={[217, 78, 65]}
                        />
                        <div className="mt-2.5 rounded-xl border-[1.5px] border-navy/15 bg-white px-3 py-2 text-xs">
                          <p className="font-bold text-navy">
                            Dự đoán: {result.classification?.predicted_label_vi}
                          </p>
                          <p className="mt-0.5 font-mono text-[11px] text-navy-muted tabular-nums">
                            {result.query?.filename} ·{' '}
                            {(result.classification?.confidence * 100).toFixed(1)}%
                          </p>
                        </div>
                      </div>

                      {/* Right: Gallery Image (Sage Mask) */}
                      <div>
                        <div className="mb-2 flex items-center justify-between">
                          <span className="inline-flex items-center gap-1.5 text-xs font-bold text-navy">
                            <span className="h-2.5 w-2.5 rounded-full border border-navy/30 bg-sage" />
                            Ca Gallery (#{match.rank})
                          </span>
                          <span className="rounded bg-sage-soft px-1.5 py-0.5 font-mono text-[10.5px] font-bold text-sage-deep tabular-nums">
                            Vùng u: {match.tumor_area_pct?.toFixed(2)}%
                          </span>
                        </div>
                        <MiniMriCanvas
                          imageUrl={match.image_url}
                          maskUrl={match.mask_url}
                          showMask={showMasks}
                          tint={[122, 178, 132]}
                        />
                        <div className="mt-2.5 rounded-xl border-[1.5px] border-navy/15 bg-white px-3 py-2 text-xs">
                          <p className="font-bold text-navy">
                            Nhãn chuẩn: {match.class_label_vi}
                          </p>
                          <p className="mt-0.5 font-mono text-[11px] text-navy-muted">
                            PID: {match.patient_id} · {match.source_dataset} · {match.plane}
                          </p>
                        </div>
                      </div>
                    </div>

                    {/* Similarity Scores */}
                    <div className="grid grid-cols-3 gap-3 border-t-[1.5px] border-navy/15 bg-cream-subtle/75 px-5 py-3.5 text-center">
                      <div className="rounded-xl border-[1.5px] border-navy/15 bg-white p-2.5">
                        <p className="text-[11px] font-semibold text-navy-muted">Toàn ảnh (A)</p>
                        <p className="mt-0.5 font-mono text-sm font-bold text-navy tabular-nums">
                          {(match.similarity_whole * 100).toFixed(1)}%
                        </p>
                      </div>
                      <div className="rounded-xl border-[1.5px] border-navy/15 bg-white p-2.5">
                        <p className="text-[11px] font-semibold text-navy-muted">Vùng u ROI (B)</p>
                        <p className="mt-0.5 font-mono text-sm font-bold text-navy tabular-nums">
                          {(match.similarity_roi * 100).toFixed(1)}%
                        </p>
                      </div>
                      <div className="rounded-xl border-[1.5px] border-coral/60 bg-coral-soft p-2.5">
                        <p className="text-[11px] font-bold text-coral">Điểm xếp hạng</p>
                        <p className="mt-0.5 font-mono text-sm font-bold text-coral tabular-nums">
                          {(match.similarity * 100).toFixed(1)}%
                        </p>
                      </div>
                    </div>
                  </motion.div>
                ) : (
                  <motion.div
                    key="tab-clinical"
                    initial={{ opacity: 0, y: 4 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -4 }}
                    transition={{ duration: 0.16 }}
                    className="space-y-4 p-5"
                  >
                    {/* Explicit Demo Notice Banner */}
                    <div className="flex items-start gap-2.5 rounded-xl border-[1.5px] border-marigold bg-marigold-soft px-3.5 py-2.5 text-xs text-navy">
                      <Info size={16} weight="fill" className="mt-0.5 shrink-0 text-coral" />
                      <div>
                        <p className="font-bold">Dữ liệu minh họa (Demo — Chưa kết nối EMR)</p>
                        <p className="mt-0.5 text-navy/85">
                          {record?.demo_notice ||
                            'Hồ sơ lâm sàng bên dưới chỉ là dữ liệu mô phỏng cấu trúc tóm tắt ca bệnh đã ẩn danh cho giai đoạn triển khai thực tế.'}
                        </p>
                      </div>
                    </div>

                    {/* Section A: Real Case Metadata from Dataset */}
                    <div className="overflow-hidden rounded-xl border-[1.5px] border-navy/18 bg-white">
                      <div className="flex items-center justify-between border-b border-navy/12 bg-sky-pastel/40 px-4 py-2.5">
                        <span className="inline-flex items-center gap-1.5 text-xs font-bold text-navy">
                          <User size={15} weight="duotone" className="text-navy" />
                          Thông tin ca bệnh (Metadata tập dữ liệu)
                        </span>
                        <span className="inline-flex items-center gap-1 rounded-md border border-navy/20 bg-cream px-2 py-0.5 text-[10.5px] font-bold text-navy">
                          <LockSimple size={11} weight="bold" className="text-coral" />
                          Đã ẩn danh PID
                        </span>
                      </div>
                      <div className="grid grid-cols-2 gap-x-4 gap-y-3 p-4 text-xs sm:grid-cols-3">
                        <div>
                          <p className="text-[11px] font-medium text-navy-muted">Mã hồ sơ (Demo)</p>
                          <p className="mt-0.5 font-mono font-bold text-navy">
                            {record?.case_code || 'EMR-DEMO'}
                          </p>
                        </div>
                        <div>
                          <p className="text-[11px] font-medium text-navy-muted">Mã bệnh nhân (PID)</p>
                          <p className="mt-0.5 font-mono font-bold text-navy">
                            {match.patient_id}
                          </p>
                        </div>
                        <div>
                          <p className="text-[11px] font-medium text-navy-muted">Nguồn dữ liệu</p>
                          <p className="mt-0.5 font-bold text-navy uppercase">
                            {match.source_dataset}
                          </p>
                        </div>
                        <div>
                          <p className="text-[11px] font-medium text-navy-muted">Chuỗi xung / Mặt phẳng</p>
                          <p className="mt-0.5 font-mono font-bold text-navy">
                            {match.sequence || 'T1-CE'} · {match.plane}
                          </p>
                        </div>
                        <div>
                          <p className="text-[11px] font-medium text-navy-muted">Nhóm tuổi / Giới tính (Demo)</p>
                          <p className="mt-0.5 font-bold text-navy">
                            {record?.demographics?.age_group} · {record?.demographics?.sex}
                          </p>
                        </div>
                        <div>
                          <p className="text-[11px] font-medium text-navy-muted">Diện tích vùng u</p>
                          <p className="mt-0.5 font-mono font-bold text-coral tabular-nums">
                            {match.tumor_area_pct?.toFixed(2)}% lát cắt
                          </p>
                        </div>
                      </div>
                    </div>

                    {/* Section B: Demo Clinical Summary */}
                    {record && (
                      <div className="overflow-hidden rounded-xl border-[1.5px] border-navy/18 bg-white">
                        <div className="flex items-center justify-between border-b border-navy/12 bg-sage/40 px-4 py-2.5">
                          <span className="inline-flex items-center gap-1.5 text-xs font-bold text-navy">
                            <Stethoscope size={15} weight="duotone" className="text-navy" />
                            Tóm tắt hồ sơ lâm sàng (Demo)
                          </span>
                          <span className="rounded-md border border-navy/20 bg-marigold/65 px-2 py-0.5 text-[10.5px] font-bold text-navy">
                            Mô phỏng EMR / HL7 FHIR
                          </span>
                        </div>
                        <div className="space-y-3 p-4 text-xs">
                          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                            <div className="rounded-xl border border-navy/12 bg-cream/80 p-3">
                              <p className="text-[11px] font-semibold text-navy-muted">
                                Chẩn đoán &amp; Phân độ mô bệnh học
                              </p>
                              <p className="mt-1 font-bold text-navy">
                                {record.pathology.diagnosis_vi}
                              </p>
                              <p className="mt-0.5 text-navy-muted">{record.pathology.who_grade}</p>
                            </div>
                            <div className="rounded-xl border border-navy/12 bg-cream/80 p-3">
                              <p className="text-[11px] font-semibold text-navy-muted">
                                Vị trí &amp; Đặc điểm hình ảnh
                              </p>
                              <p className="mt-1 font-bold text-navy">
                                {record.pathology.location}
                              </p>
                              <p className="mt-0.5 text-navy-muted">{record.pathology.margins}</p>
                            </div>
                          </div>

                          <div className="rounded-xl border border-navy/12 bg-cream/80 p-3">
                            <p className="text-[11px] font-semibold text-navy-muted">
                              Biểu hiện lâm sàng khởi phát (Demo)
                            </p>
                            <p className="mt-1 leading-relaxed text-navy">
                              {record.clinical_presentation}
                            </p>
                          </div>

                          <div className="rounded-xl border border-navy/12 bg-cream/80 p-3">
                            <p className="text-[11px] font-semibold text-navy-muted">
                              Hướng xử trí tham khảo (Demo)
                            </p>
                            <p className="mt-1 leading-relaxed text-navy">
                              {record.management_summary}
                            </p>
                          </div>
                        </div>
                      </div>
                    )}
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}

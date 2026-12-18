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

function MiniMriCanvas({ imageUrl, maskUrl, showMask, tint = [37, 99, 235] }) {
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
              d[i + 3] = 120;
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
      className="aspect-square w-full rounded-lg bg-black object-contain ring-1 ring-gray-200"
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
          className="fixed inset-0 z-50 flex items-center justify-center bg-gray-900/45 p-4 backdrop-blur-xs"
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.96, y: 10 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.97, y: 8 }}
            transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
            onClick={(e) => e.stopPropagation()}
            className="flex max-h-[90vh] w-full max-w-3xl flex-col overflow-hidden rounded-xl border border-gray-200 bg-white shadow-2xl"
          >
            {/* Header */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-gray-200 px-5 py-3.5">
              <div>
                <h3 className="text-sm font-semibold text-gray-900 tabular-nums">
                  Ca tương tự · Hạng #{match.rank} ({(match.similarity * 100).toFixed(1)}%)
                </h3>
                <p className="font-mono text-[11px] text-gray-500">
                  PID: {match.patient_id} · {match.class_label_vi}
                </p>
              </div>

              <div className="flex items-center gap-2">
                {activeTab === 'compare' && (
                  <button
                    type="button"
                    onClick={() => setShowMasks((v) => !v)}
                    className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                      showMasks
                        ? 'border-blue-300 bg-blue-50 text-blue-800'
                        : 'border-gray-200 bg-white text-gray-600 hover:bg-gray-50'
                    }`}
                  >
                    <Stack size={14} weight="regular" />
                    {showMasks ? 'Đang hiện Mask' : 'Ẩn Mask'}
                  </button>
                )}
                <button
                  type="button"
                  onClick={onClose}
                  className="rounded-md p-1.5 text-gray-400 transition-colors hover:bg-gray-100 hover:text-gray-700"
                >
                  <X size={18} />
                </button>
              </div>
            </div>

            {/* Segmented Tab Bar */}
            <div className="border-b border-gray-200 bg-gray-50/80 px-5 py-2">
              <div className="inline-flex rounded-lg border border-gray-200 bg-gray-100/90 p-0.5">
                {MODAL_TABS.map(({ id, label, icon: Icon }) => {
                  const active = activeTab === id;
                  return (
                    <button
                      key={id}
                      type="button"
                      onClick={() => setActiveTab(id)}
                      className={`relative flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors ${
                        active ? 'text-gray-900' : 'text-gray-500 hover:text-gray-800'
                      }`}
                    >
                      {active && (
                        <motion.span
                          layoutId="compareModalTab"
                          transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
                          className="absolute inset-0 rounded-md bg-white shadow-xs"
                        />
                      )}
                      <Icon size={14} weight={active ? 'duotone' : 'regular'} className="relative z-10" />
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
                      <div>
                        <div className="mb-2 flex items-center justify-between">
                          <span className="text-xs font-semibold text-gray-900">
                            Ảnh Truy vấn (Query)
                          </span>
                          <span className="font-mono text-[11px] text-gray-500 tabular-nums">
                            Vùng u: {result.segmentation?.tumor_area_pct?.toFixed(2)}%
                          </span>
                        </div>
                        <MiniMriCanvas
                          imageUrl={result.query?.preview_url}
                          maskUrl={result.segmentation?.mask_url}
                          showMask={showMasks}
                          tint={[37, 99, 235]}
                        />
                        <div className="mt-2.5 rounded-lg border border-gray-200 bg-gray-50 px-3 py-2 text-xs">
                          <p className="font-medium text-gray-900">
                            Dự đoán: {result.classification?.predicted_label_vi}
                          </p>
                          <p className="mt-0.5 font-mono text-[11px] text-gray-500 tabular-nums">
                            {result.query?.filename} ·{' '}
                            {(result.classification?.confidence * 100).toFixed(1)}%
                          </p>
                        </div>
                      </div>

                      <div>
                        <div className="mb-2 flex items-center justify-between">
                          <span className="text-xs font-semibold text-gray-900">
                            Ca Gallery (#{match.rank})
                          </span>
                          <span className="font-mono text-[11px] text-gray-500 tabular-nums">
                            Vùng u: {match.tumor_area_pct?.toFixed(2)}%
                          </span>
                        </div>
                        <MiniMriCanvas
                          imageUrl={match.image_url}
                          maskUrl={match.mask_url}
                          showMask={showMasks}
                          tint={[5, 150, 105]}
                        />
                        <div className="mt-2.5 rounded-lg border border-gray-200 bg-gray-50 px-3 py-2 text-xs">
                          <p className="font-medium text-gray-900">
                            Nhãn chuẩn: {match.class_label_vi}
                          </p>
                          <p className="mt-0.5 font-mono text-[11px] text-gray-500">
                            PID: {match.patient_id} · {match.source_dataset} · {match.plane}
                          </p>
                        </div>
                      </div>
                    </div>

                    {/* Similarity Scores */}
                    <div className="grid grid-cols-3 gap-3 border-t border-gray-200 bg-gray-50 px-5 py-3 text-center">
                      <div className="rounded-lg border border-gray-200 bg-white p-2">
                        <p className="text-[11px] text-gray-500">Toàn ảnh (A)</p>
                        <p className="mt-0.5 font-mono text-sm font-semibold text-gray-900 tabular-nums">
                          {(match.similarity_whole * 100).toFixed(1)}%
                        </p>
                      </div>
                      <div className="rounded-lg border border-gray-200 bg-white p-2">
                        <p className="text-[11px] text-gray-500">Vùng u ROI (B)</p>
                        <p className="mt-0.5 font-mono text-sm font-semibold text-gray-900 tabular-nums">
                          {(match.similarity_roi * 100).toFixed(1)}%
                        </p>
                      </div>
                      <div className="rounded-lg border border-blue-200 bg-blue-50/70 p-2">
                        <p className="text-[11px] font-medium text-blue-800">Điểm xếp hạng</p>
                        <p className="mt-0.5 font-mono text-sm font-semibold text-blue-800 tabular-nums">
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
                    <div className="flex items-start gap-2.5 rounded-lg border border-amber-200 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-900">
                      <Info size={16} weight="fill" className="mt-0.5 shrink-0 text-amber-600" />
                      <div>
                        <p className="font-semibold">Dữ liệu minh họa (Demo — Chưa kết nối EMR)</p>
                        <p className="mt-0.5 text-amber-800">
                          {record?.demo_notice ||
                            'Hồ sơ lâm sàng bên dưới chỉ là dữ liệu mô phỏng cấu trúc tóm tắt ca bệnh đã ẩn danh cho giai đoạn triển khai thực tế.'}
                        </p>
                      </div>
                    </div>

                    {/* Section A: Real Case Metadata from Dataset */}
                    <div className="rounded-lg border border-gray-200 bg-white">
                      <div className="flex items-center justify-between border-b border-gray-100 px-4 py-2.5">
                        <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-gray-900">
                          <User size={15} weight="duotone" className="text-blue-700" />
                          Thông tin ca bệnh (Metadata tập dữ liệu)
                        </span>
                        <span className="inline-flex items-center gap-1 rounded border border-gray-200 bg-gray-50 px-2 py-0.5 text-[10.5px] font-medium text-gray-600">
                          <LockSimple size={11} weight="bold" />
                          Đã ẩn danh PID
                        </span>
                      </div>
                      <div className="grid grid-cols-2 gap-x-4 gap-y-3 p-4 text-xs sm:grid-cols-3">
                        <div>
                          <p className="text-[11px] text-gray-500">Mã hồ sơ (Demo)</p>
                          <p className="mt-0.5 font-mono font-medium text-gray-900">
                            {record?.case_code || 'EMR-DEMO'}
                          </p>
                        </div>
                        <div>
                          <p className="text-[11px] text-gray-500">Mã bệnh nhân (PID)</p>
                          <p className="mt-0.5 font-mono font-medium text-gray-900">
                            {match.patient_id}
                          </p>
                        </div>
                        <div>
                          <p className="text-[11px] text-gray-500">Nguồn dữ liệu</p>
                          <p className="mt-0.5 font-medium text-gray-900 uppercase">
                            {match.source_dataset}
                          </p>
                        </div>
                        <div>
                          <p className="text-[11px] text-gray-500">Chuỗi xung / Mặt phẳng</p>
                          <p className="mt-0.5 font-mono font-medium text-gray-900">
                            {match.sequence || 'T1-CE'} · {match.plane}
                          </p>
                        </div>
                        <div>
                          <p className="text-[11px] text-gray-500">Nhóm tuổi / Giới tính (Demo)</p>
                          <p className="mt-0.5 font-medium text-gray-900">
                            {record?.demographics?.age_group} · {record?.demographics?.sex}
                          </p>
                        </div>
                        <div>
                          <p className="text-[11px] text-gray-500">Diện tích vùng u</p>
                          <p className="mt-0.5 font-mono font-medium text-gray-900 tabular-nums">
                            {match.tumor_area_pct?.toFixed(2)}% lát cắt
                          </p>
                        </div>
                      </div>
                    </div>

                    {/* Section B: Demo Clinical Summary */}
                    {record && (
                      <div className="rounded-lg border border-gray-200 bg-white">
                        <div className="flex items-center justify-between border-b border-gray-100 px-4 py-2.5">
                          <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-gray-900">
                            <Stethoscope size={15} weight="duotone" className="text-blue-700" />
                            Tóm tắt hồ sơ lâm sàng (Demo)
                          </span>
                          <span className="rounded border border-amber-200 bg-amber-50 px-2 py-0.5 text-[10.5px] font-medium text-amber-800">
                            Mô phỏng EMR / HL7 FHIR
                          </span>
                        </div>
                        <div className="space-y-3 p-4 text-xs">
                          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                            <div className="rounded-md border border-gray-100 bg-gray-50/70 p-3">
                              <p className="text-[11px] font-medium text-gray-500">
                                Chẩn đoán &amp; Phân độ mô bệnh học
                              </p>
                              <p className="mt-1 font-semibold text-gray-900">
                                {record.pathology.diagnosis_vi}
                              </p>
                              <p className="mt-0.5 text-gray-600">{record.pathology.who_grade}</p>
                            </div>
                            <div className="rounded-md border border-gray-100 bg-gray-50/70 p-3">
                              <p className="text-[11px] font-medium text-gray-500">
                                Vị trí &amp; Đặc điểm hình ảnh
                              </p>
                              <p className="mt-1 font-medium text-gray-900">
                                {record.pathology.location}
                              </p>
                              <p className="mt-0.5 text-gray-600">{record.pathology.margins}</p>
                            </div>
                          </div>

                          <div className="rounded-md border border-gray-100 bg-gray-50/70 p-3">
                            <p className="text-[11px] font-medium text-gray-500">
                              Biểu hiện lâm sàng khởi phát (Demo)
                            </p>
                            <p className="mt-1 leading-relaxed text-gray-800">
                              {record.clinical_presentation}
                            </p>
                          </div>

                          <div className="rounded-md border border-gray-100 bg-gray-50/70 p-3">
                            <p className="text-[11px] font-medium text-gray-500">
                              Hướng xử trí tham khảo (Demo)
                            </p>
                            <p className="mt-1 leading-relaxed text-gray-800">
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

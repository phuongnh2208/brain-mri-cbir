import React from 'react';
import { motion } from 'framer-motion';
import {
  ChartBarHorizontal,
  CheckCircle,
  Cpu,
  Timer,
  WarningCircle,
} from '@phosphor-icons/react';

export function ClassificationCard({ result }) {
  const cls = result?.classification;
  const lat = result?.latency_ms;
  if (!cls) return null;

  const pct = (cls.confidence * 100).toFixed(1);

  const latencySegments = lat
    ? [
        { label: 'Tiền xử lý', value: lat.preprocess, color: 'bg-gray-400' },
        { label: 'Phân đoạn', value: lat.segmentation, color: 'bg-blue-700' },
        { label: 'Embedding', value: lat.embedding, color: 'bg-blue-400' },
        { label: 'FAISS', value: lat.faiss_search, color: 'bg-emerald-600' },
      ]
    : [];

  return (
    <motion.section
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28, delay: 0.04, ease: [0.22, 1, 0.36, 1] }}
      className="flex flex-col justify-between rounded-xl border border-gray-200 bg-white p-4"
    >
      <div>
        <div className="mb-3.5 flex items-center justify-between">
          <div className="flex items-center gap-2 text-gray-900">
            <ChartBarHorizontal size={16} weight="duotone" className="text-blue-700" />
            <h2 className="text-[13px] font-semibold">Tác vụ A · Phân lớp Khối u</h2>
          </div>
          <span className="rounded border border-gray-200 bg-gray-50 px-2 py-0.5 font-mono text-[10.5px] font-medium text-gray-600">
            {result?.model_info?.dataset_branch === 'brisc2025' ? '4 lớp' : '3 lớp'}
          </span>
        </div>

        {/* Clean Summary Box */}
        <div className="rounded-lg border border-gray-200 bg-gray-50/70 p-3.5">
          <div className="flex items-start justify-between gap-3">
            <div>
              <p className="text-[11px] font-medium text-gray-500">Nhãn dự đoán chính</p>
              <h3 className="mt-0.5 text-base font-semibold tracking-tight text-gray-900">
                {cls.predicted_label_vi}
              </h3>
            </div>
            <span
              className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 font-mono text-xs font-semibold tabular-nums ${
                cls.low_confidence_warning
                  ? 'border-amber-200 bg-amber-50 text-amber-800'
                  : 'border-emerald-200 bg-emerald-50 text-emerald-800'
              }`}
            >
              {cls.low_confidence_warning ? (
                <WarningCircle size={14} weight="fill" />
              ) : (
                <CheckCircle size={14} weight="fill" />
              )}
              {pct}%
            </span>
          </div>
        </div>

        {/* Low Confidence Warning (< 70%) */}
        {cls.low_confidence_warning && (
          <div className="mt-3 flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2.5 text-xs text-amber-900">
            <WarningCircle size={16} weight="fill" className="mt-0.5 shrink-0 text-amber-600" />
            <div>
              <p className="font-semibold">Độ tin cậy thấp (&lt; 70%)</p>
              <p className="mt-0.5 text-amber-800">
                Xác suất cao nhất chỉ đạt {pct}%. Cần đối chiếu bản đồ nhiệt Grad-CAM++ và các ca
                tương tự bên dưới.
              </p>
            </div>
          </div>
        )}

        {/* Crisp Probability Distribution */}
        <div className="mt-4 space-y-3">
          {cls.probabilities.map((item, idx) => {
            const valPct = (item.prob * 100).toFixed(1);
            const isTop = idx === 0;
            return (
              <div key={item.class}>
                <div className="mb-1 flex items-center justify-between text-xs">
                  <span className={isTop ? 'font-semibold text-gray-900' : 'text-gray-600'}>
                    {item.label_vi}
                  </span>
                  <span className="font-mono font-medium text-gray-800 tabular-nums">
                    {valPct}%
                  </span>
                </div>
                <div className="h-2 w-full overflow-hidden rounded-full bg-gray-100">
                  <motion.div
                    initial={{ width: 0 }}
                    animate={{ width: `${Math.max(1.5, item.prob * 100)}%` }}
                    transition={{
                      duration: 0.45,
                      delay: idx * 0.05,
                      ease: [0.22, 1, 0.36, 1],
                    }}
                    className={`h-full rounded-full ${isTop ? 'bg-blue-700' : 'bg-gray-400/75'}`}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Latency Breakdown */}
      {lat && (
        <div className="mt-5 border-t border-gray-100 pt-3.5">
          <div className="mb-2 flex items-center justify-between text-xs">
            <span className="inline-flex items-center gap-1.5 font-medium text-gray-600">
              <Timer size={14} weight="regular" className="text-gray-400" />
              Độ trễ suy luận
            </span>
            <span className="font-mono font-semibold text-gray-900 tabular-nums">
              {lat.total} ms
            </span>
          </div>

          <div className="flex h-1.5 w-full overflow-hidden rounded-full bg-gray-100">
            {latencySegments.map((seg) => (
              <motion.div
                key={seg.label}
                initial={{ width: 0 }}
                animate={{ width: `${(seg.value / Math.max(lat.total, 0.1)) * 100}%` }}
                transition={{ duration: 0.4, ease: [0.22, 1, 0.36, 1] }}
                className={seg.color}
                title={`${seg.label}: ${seg.value} ms`}
              />
            ))}
          </div>

          <div className="mt-2.5 grid grid-cols-2 gap-x-3 gap-y-1.5 sm:grid-cols-4">
            {latencySegments.map((seg) => (
              <div key={seg.label} className="flex items-center gap-1.5 text-[11px] text-gray-500">
                <span className={`h-2 w-2 shrink-0 rounded-xs ${seg.color}`} />
                <span className="truncate">{seg.label}</span>
                <span className="ml-auto font-mono font-medium text-gray-700 tabular-nums">
                  {seg.value}
                </span>
              </div>
            ))}
          </div>

          <div className="mt-3 flex items-center gap-1.5 rounded-md border border-gray-100 bg-gray-50 px-2.5 py-1.5 text-[11px] text-gray-500">
            <Cpu size={14} weight="regular" className="shrink-0 text-gray-400" />
            <span className="truncate font-mono text-[10.5px]">
              {result?.model_info?.classifier} · {result?.model_info?.segmenter}
            </span>
          </div>
        </div>
      )}
    </motion.section>
  );
}

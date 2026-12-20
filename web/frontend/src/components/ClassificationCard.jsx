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
        { label: 'Tiền xử lý', value: lat.preprocess, color: 'bg-sky-pastel' },
        { label: 'Phân đoạn', value: lat.segmentation, color: 'bg-coral' },
        { label: 'Embedding', value: lat.embedding, color: 'bg-marigold' },
        { label: 'FAISS', value: lat.faiss_search, color: 'bg-sage' },
      ]
    : [];

  const getBarColor = (idx) => {
    if (idx === 0) return 'bg-coral';
    if (idx === 1) return 'bg-sky-deep';
    if (idx === 2) return 'bg-sage';
    return 'bg-marigold';
  };

  return (
    <motion.section
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28, delay: 0.04, ease: [0.22, 1, 0.36, 1] }}
      className="studio-card flex h-full flex-col justify-between overflow-hidden"
    >
      <div>
        {/* Coral-Pastel Studio Header */}
        <div className="flex items-center justify-between border-b-[1.5px] border-navy/12 bg-coral-pastel/30 px-4 py-3">
          <div className="flex items-center gap-2 text-navy">
            <span className="rounded-md bg-coral px-1.5 py-0.5 font-mono text-[10px] font-bold text-cream">
              TÁC VỤ A
            </span>
            <ChartBarHorizontal size={16} weight="duotone" className="text-navy" />
            <h2 className="text-[13px] font-bold">Phân lớp Khối u</h2>
          </div>
          <span className="rounded-lg border border-navy/20 bg-cream px-2 py-0.5 font-mono text-[10.5px] font-bold text-navy">
            {result?.model_info?.dataset_branch === 'brisc2025' ? '4 lớp · BRISC' : '3 lớp · Figshare'}
          </span>
        </div>

        <div className="p-4">
          {/* Featured Prediction Hero Box */}
          <div
            className={`rounded-xl border-[1.5px] p-3.5 ${
              cls.low_confidence_warning
                ? 'border-marigold bg-marigold-soft'
                : 'border-navy/20 bg-sage-soft/80'
            }`}
          >
            <div className="flex items-start justify-between gap-3">
              <div>
                <p className="font-mono text-[10.5px] font-semibold tracking-wide text-navy-muted uppercase">
                  Nhãn dự đoán chính
                </p>
                <h3 className="mt-1 text-base font-bold tracking-tight text-navy">
                  {cls.predicted_label_vi}
                </h3>
              </div>
              <span
                className={`inline-flex items-center gap-1 rounded-lg border-[1.5px] px-2.5 py-1 font-mono text-xs font-bold tabular-nums ${
                  cls.low_confidence_warning
                    ? 'border-navy/25 bg-marigold text-navy'
                    : 'border-navy/25 bg-sage text-navy'
                }`}
              >
                {cls.low_confidence_warning ? (
                  <WarningCircle size={14} weight="fill" className="text-coral" />
                ) : (
                  <CheckCircle size={14} weight="fill" className="text-navy" />
                )}
                {pct}%
              </span>
            </div>
          </div>

          {/* Low Confidence Warning (< 70%) */}
          {cls.low_confidence_warning && (
            <div className="mt-3 flex items-start gap-2 rounded-xl border-[1.5px] border-coral/45 bg-coral-soft/85 px-3 py-2.5 text-xs text-navy">
              <WarningCircle size={16} weight="fill" className="mt-0.5 shrink-0 text-coral" />
              <div>
                <p className="font-bold text-coral">Cảnh báo độ tin cậy thấp (&lt; 70%)</p>
                <p className="mt-0.5 text-navy/90">
                  Xác suất cao nhất chỉ đạt {pct}%. Cần đối chiếu bản đồ nhiệt Grad-CAM++ và các ca
                  tương tự bên dưới.
                </p>
              </div>
            </div>
          )}

          {/* Crisp Probability Distribution */}
          <div className="mt-4 space-y-3">
            <p className="font-mono text-[10.5px] font-semibold tracking-wide text-navy-muted uppercase">
              Phân bố xác suất các lớp
            </p>
            {cls.probabilities.map((item, idx) => {
              const valPct = (item.prob * 100).toFixed(1);
              const isTop = idx === 0;
              return (
                <div key={item.class}>
                  <div className="mb-1 flex items-center justify-between text-xs">
                    <span className={isTop ? 'font-bold text-navy' : 'font-medium text-navy-muted'}>
                      {item.label_vi}
                    </span>
                    <span
                      className={`font-mono font-bold tabular-nums ${
                        isTop ? 'text-coral' : 'text-navy'
                      }`}
                    >
                      {valPct}%
                    </span>
                  </div>
                  <div className="h-2.5 w-full overflow-hidden rounded-full border border-navy/12 bg-cream-subtle">
                    <motion.div
                      initial={{ width: 0 }}
                      animate={{ width: `${Math.max(2, item.prob * 100)}%` }}
                      transition={{
                        duration: 0.45,
                        delay: idx * 0.05,
                        ease: [0.22, 1, 0.36, 1],
                      }}
                      className={`h-full rounded-full ${getBarColor(idx)}`}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>

      {/* Latency Breakdown Footer */}
      {lat && (
        <div className="border-t-[1.5px] border-navy/12 bg-cream/75 p-4">
          <div className="mb-2 flex items-center justify-between text-xs">
            <span className="inline-flex items-center gap-1.5 font-semibold text-navy">
              <Timer size={14} weight="bold" className="text-coral" />
              Phân rã độ trễ suy luận
            </span>
            <span className="rounded-md border border-navy/15 bg-white px-2 py-0.5 font-mono text-[11px] font-bold text-navy tabular-nums">
              {lat.total} ms
            </span>
          </div>

          <div className="flex h-2 w-full overflow-hidden rounded-full border border-navy/15 bg-white">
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
              <div key={seg.label} className="flex items-center gap-1.5 text-[11px] text-navy-muted">
                <span className={`h-2.5 w-2.5 shrink-0 rounded-xs border border-navy/25 ${seg.color}`} />
                <span className="truncate font-medium">{seg.label}</span>
                <span className="ml-auto font-mono font-bold text-navy tabular-nums">
                  {seg.value}
                </span>
              </div>
            ))}
          </div>

          <div className="mt-3 flex items-center gap-1.5 rounded-lg border border-navy/15 bg-white px-2.5 py-1.5 text-[11px] text-navy">
            <Cpu size={14} weight="duotone" className="shrink-0 text-coral" />
            <span className="truncate font-mono text-[10.5px] font-medium">
              {result?.model_info?.classifier} · {result?.model_info?.segmenter}
            </span>
          </div>
        </div>
      )}
    </motion.section>
  );
}

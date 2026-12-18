import React from 'react';
import { motion } from 'framer-motion';
import { ArrowsLeftRight, Database, MagnifyingGlass } from '@phosphor-icons/react';

const MODE_LABELS = {
  A: 'Phương án A · Toàn ảnh',
  B: 'Phương án B · Vùng u ROI',
  C: 'Phương án C · Hybrid',
};

export function CbirGrid({ result, onSelectMatch }) {
  const cbir = result?.cbir;
  if (!cbir) return null;

  return (
    <motion.section
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, delay: 0.08, ease: [0.22, 1, 0.36, 1] }}
      className="rounded-xl border border-gray-200 bg-white p-4"
    >
      {/* Header */}
      <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2.5">
        <div className="flex items-center gap-2">
          <MagnifyingGlass size={16} weight="duotone" className="text-blue-700" />
          <div>
            <h2 className="text-[13px] font-semibold text-gray-900">
              Tác vụ C · Top-{cbir.results.length} Ca MRI Tương tự
            </h2>
            <p className="text-[11px] text-gray-500">
              Chọn một ca bên dưới để mở đối chiếu song song với ảnh truy vấn
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <span className="inline-flex items-center gap-1.5 rounded-md border border-blue-200 bg-blue-50/70 px-2.5 py-1 text-[11px] font-medium text-blue-800">
            <Database size={13} weight="regular" />
            {MODE_LABELS[cbir.effective_mode]}
          </span>
          {cbir.unique_patients && (
            <span className="rounded-md border border-gray-200 bg-gray-50 px-2 py-1 text-[11px] font-medium text-gray-600">
              Unique PID
            </span>
          )}
        </div>
      </div>

      {/* Clean Grid */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
        {cbir.results.map((item, idx) => {
          const simPct = (item.similarity * 100).toFixed(1);

          return (
            <motion.button
              key={`${item.image_id}-${item.rank}`}
              type="button"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{
                duration: 0.28,
                delay: idx * 0.035,
                ease: [0.22, 1, 0.36, 1],
              }}
              whileHover={{ y: -2 }}
              whileTap={{ scale: 0.985 }}
              onClick={() => onSelectMatch(item)}
              className="group flex flex-col overflow-hidden rounded-lg border border-gray-200 bg-white text-left transition-colors hover:border-blue-400"
            >
              <div className="relative aspect-square w-full overflow-hidden bg-black">
                <img
                  src={item.image_url}
                  alt={item.image_id}
                  className="h-full w-full object-cover transition-transform duration-300 ease-out group-hover:scale-105"
                  loading="lazy"
                />
                <span className="absolute top-2 left-2 rounded bg-gray-950/80 px-1.5 py-0.5 font-mono text-[10px] font-medium text-white tabular-nums">
                  #{item.rank}
                </span>
                <span className="absolute top-2 right-2 rounded bg-blue-700/95 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-white tabular-nums">
                  {simPct}%
                </span>
                <div className="absolute inset-x-0 bottom-0 flex items-center justify-end bg-gradient-to-t from-black/70 to-transparent px-2 py-1.5 opacity-0 transition-opacity duration-200 group-hover:opacity-100">
                  <span className="inline-flex items-center gap-1 rounded bg-white px-1.5 py-0.5 text-[10px] font-semibold text-gray-900">
                    <ArrowsLeftRight size={11} weight="bold" />
                    Đối chiếu
                  </span>
                </div>
              </div>

              <div className="flex flex-1 flex-col justify-between p-2.5">
                <p className="truncate text-xs font-semibold text-gray-900">{item.short_vi}</p>
                <div className="mt-1.5 flex items-center justify-between text-[10.5px] text-gray-500">
                  <span className="truncate font-mono">{item.patient_id}</span>
                  <span className="shrink-0 font-mono text-[10px] text-gray-400">{item.plane}</span>
                </div>
              </div>
            </motion.button>
          );
        })}
      </div>
    </motion.section>
  );
}

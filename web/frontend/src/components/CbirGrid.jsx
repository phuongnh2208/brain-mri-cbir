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
      className="studio-card overflow-hidden"
    >
      {/* Sage Green Studio Header */}
      <div className="flex flex-wrap items-center justify-between gap-2.5 border-b-[1.5px] border-navy/12 bg-sage/45 px-4 py-3">
        <div className="flex items-center gap-2.5">
          <span className="rounded-md bg-navy px-1.5 py-0.5 font-mono text-[10px] font-bold text-cream">
            TÁC VỤ C
          </span>
          <MagnifyingGlass size={16} weight="bold" className="text-navy" />
          <div>
            <h2 className="text-[13px] font-bold text-navy">
              Top-{cbir.results.length} Ca MRI Tương tự trong Gallery
            </h2>
            <p className="text-[11px] font-medium text-navy-muted">
              Nhấp vào một ca bên dưới để mở bảng đối chiếu song song &amp; hồ sơ lâm sàng
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <span className="inline-flex items-center gap-1.5 rounded-lg border-[1.5px] border-navy/20 bg-cream px-2.5 py-1 text-[11px] font-bold text-navy">
            <Database size={13} weight="duotone" className="text-coral" />
            {MODE_LABELS[cbir.effective_mode]}
          </span>
          {cbir.unique_patients && (
            <span className="rounded-lg border border-navy/20 bg-sky-pastel/70 px-2 py-1 font-mono text-[10.5px] font-bold text-navy">
              Unique PID
            </span>
          )}
        </div>
      </div>

      {/* Gallery Grid */}
      <div className="p-4">
        <div className="grid grid-cols-2 gap-3.5 sm:grid-cols-3 lg:grid-cols-5">
          {cbir.results.map((item, idx) => {
            const simPct = (item.similarity * 100).toFixed(1);
            const sameClass = item.class_label === result?.classification?.predicted_class;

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
                whileHover={{ y: -3 }}
                whileTap={{ scale: 0.985 }}
                onClick={() => onSelectMatch(item)}
                className="group flex cursor-pointer flex-col overflow-hidden rounded-xl border-[1.5px] border-navy/18 bg-cream/70 text-left transition-all duration-150 hover:border-coral hover:bg-white hover:shadow-[0_3px_0_0_#D94E41]"
              >
                <div className="relative aspect-square w-full overflow-hidden border-b border-navy/15 bg-[#0E161E]">
                  <img
                    src={item.image_url}
                    alt={item.image_id}
                    className="h-full w-full object-cover transition-transform duration-300 ease-out group-hover:scale-105"
                    loading="lazy"
                  />
                  <span className="absolute top-2 left-2 rounded-md border border-cream/20 bg-navy/90 px-1.5 py-0.5 font-mono text-[10px] font-bold text-cream tabular-nums">
                    #{item.rank}
                  </span>
                  <span className="absolute top-2 right-2 rounded-md border border-navy/35 bg-coral px-1.5 py-0.5 font-mono text-[10px] font-bold text-cream shadow-2xs tabular-nums">
                    {simPct}%
                  </span>
                  <div className="absolute inset-x-0 bottom-0 flex items-center justify-end bg-gradient-to-t from-navy/85 to-transparent px-2 py-2 opacity-0 transition-opacity duration-200 group-hover:opacity-100">
                    <span className="inline-flex items-center gap-1 rounded-md border border-navy bg-marigold px-2 py-0.5 text-[10px] font-bold text-navy shadow-xs">
                      <ArrowsLeftRight size={11} weight="bold" />
                      Đối chiếu
                    </span>
                  </div>
                </div>

                <div className="flex flex-1 flex-col justify-between p-2.5">
                  <div className="flex items-center justify-between gap-1.5">
                    <p className="truncate text-xs font-bold text-navy">{item.short_vi}</p>
                    <span
                      className={`h-2 w-2 shrink-0 rounded-full border border-navy/25 ${
                        sameClass ? 'bg-sage' : 'bg-marigold'
                      }`}
                      title={sameClass ? 'Cùng lớp với nhãn dự đoán' : 'Khác lớp với nhãn dự đoán'}
                    />
                  </div>
                  <div className="mt-2 flex items-center justify-between gap-1 text-[10.5px]">
                    <span className="truncate font-mono font-medium text-navy-muted">
                      {item.patient_id}
                    </span>
                    <span className="shrink-0 rounded bg-sky-pastel/55 px-1.5 py-0.2 font-mono text-[9.5px] font-bold text-navy">
                      {item.plane}
                    </span>
                  </div>
                </div>
              </motion.button>
            );
          })}
        </div>
      </div>
    </motion.section>
  );
}

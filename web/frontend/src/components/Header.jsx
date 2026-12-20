import React, { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  CaretDown,
  ClockCounterClockwise,
  Code,
  Export,
  HardDrives,
  Printer,
  Scan,
} from '@phosphor-icons/react';

export function Header({
  health,
  historyCount,
  onOpenHistory,
  result,
  onExportJson,
  onPrintPdf,
}) {
  const isLive = health?.mode === 'python' && health?.status === 'ok';
  const [exportOpen, setExportOpen] = useState(false);
  const dropdownRef = useRef(null);

  useEffect(() => {
    const handleClickOutside = (e) => {
      if (dropdownRef.current && !dropdownRef.current.contains(e.target)) {
        setExportOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  return (
    <header className="sticky top-0 z-30 border-b-[1.5px] border-navy/15 bg-cream/95 backdrop-blur-md">
      {/* Signature 5-Color Palette Ribbon */}
      <div className="grid h-1 w-full grid-cols-5">
        <div className="bg-navy" />
        <div className="bg-sky-pastel" />
        <div className="bg-marigold" />
        <div className="bg-coral" />
        <div className="bg-sage" />
      </div>

      <div className="mx-auto flex h-15 max-w-[1460px] items-center justify-between gap-3 px-4 sm:px-6 lg:px-8">
        {/* Brand Identity */}
        <div className="flex min-w-0 items-center gap-3">
          <div className="relative flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border-[1.5px] border-navy bg-navy text-cream shadow-[0_2px_0_0_#D94E41]">
            <Scan size={19} weight="bold" />
            <span className="absolute -top-1 -right-1 h-2.5 w-2.5 rounded-full border-[1.5px] border-cream bg-coral" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h1 className="whitespace-nowrap text-[15.5px] font-bold tracking-tight text-navy">
                Brain MRI CBIR
              </h1>
              <span className="hidden rounded-full border border-navy/15 bg-sky-pastel/60 px-2 py-0.5 font-mono text-[10px] font-semibold tracking-wide text-navy sm:inline-block">
                CLINICAL STUDIO
              </span>
            </div>
            <p className="hidden truncate text-[11px] font-medium text-navy-muted lg:block">
              Phân lớp khối u · Phân đoạn ROI · Truy xuất ca tương tự
            </p>
          </div>
        </div>

        {/* Center 3-Task Pipeline Strip (Desktop) */}
        <div className="hidden items-center gap-1.5 rounded-full border border-navy/15 bg-white px-2.5 py-1 shadow-2xs xl:flex">
          <span className="inline-flex items-center gap-1.5 rounded-full bg-coral-soft px-2.5 py-0.5 text-[11px] font-semibold text-navy">
            <span className="h-2 w-2 rounded-full bg-coral" />
            A · Phân lớp
          </span>
          <span className="text-xs text-navy/30">→</span>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-pastel/55 px-2.5 py-0.5 text-[11px] font-semibold text-navy">
            <span className="h-2 w-2 rounded-full bg-navy" />
            B · Phân đoạn
          </span>
          <span className="text-xs text-navy/30">→</span>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-sage/50 px-2.5 py-0.5 text-[11px] font-semibold text-navy">
            <span className="h-2 w-2 rounded-full bg-sage-deep" />
            C · CBIR
          </span>
        </div>

        {/* Right Controls */}
        <div className="flex shrink-0 items-center gap-2">
          {/* Model Status */}
          <div
            title={health?.message || 'Trạng thái dịch vụ suy luận'}
            className={`hidden items-center gap-1.5 whitespace-nowrap rounded-lg border-[1.5px] px-2.5 py-1.5 text-xs font-semibold text-navy sm:flex ${
              isLive
                ? 'border-navy/20 bg-sage/45'
                : 'border-navy/20 bg-marigold/55'
            }`}
          >
            <span
              className={`h-2 w-2 shrink-0 rounded-full border border-navy/30 ${
                isLive ? 'bg-sage-deep' : 'bg-coral'
              }`}
            />
            <HardDrives size={14} weight="duotone" className="text-navy" />
            <span>{isLive ? 'Model Live' : 'Mock Mode'}</span>
          </div>

          {/* Export Dropdown ("Xuất báo cáo") */}
          {result && (
            <div ref={dropdownRef} className="relative">
              <motion.button
                type="button"
                whileTap={{ scale: 0.97 }}
                onClick={() => setExportOpen((v) => !v)}
                className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg border-[1.5px] border-navy/25 bg-sky-pastel/75 px-3 py-1.5 text-xs font-semibold text-navy shadow-[0_2px_0_0_rgba(41,62,80,0.12)] transition-colors hover:bg-sky-pastel"
              >
                <Export size={15} weight="bold" />
                <span>Xuất báo cáo</span>
                <CaretDown
                  size={12}
                  weight="bold"
                  className={`transition-transform duration-150 ${exportOpen ? 'rotate-180' : ''}`}
                />
              </motion.button>

              <AnimatePresence>
                {exportOpen && (
                  <motion.div
                    initial={{ opacity: 0, y: 6, scale: 0.97 }}
                    animate={{ opacity: 1, y: 0, scale: 1 }}
                    exit={{ opacity: 0, y: 4, scale: 0.97 }}
                    transition={{ duration: 0.15, ease: [0.22, 1, 0.36, 1] }}
                    className="absolute right-0 mt-2 w-56 overflow-hidden rounded-xl border-[1.5px] border-navy/25 bg-white p-1.5 shadow-xl"
                  >
                    <button
                      type="button"
                      onClick={() => {
                        setExportOpen(false);
                        onPrintPdf();
                      }}
                      className="flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs text-navy transition-colors hover:bg-coral-soft/70"
                    >
                      <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-navy/15 bg-coral-soft text-coral">
                        <Printer size={15} weight="duotone" />
                      </div>
                      <div>
                        <p className="font-semibold text-navy">In / Lưu báo cáo PDF</p>
                        <p className="text-[10.5px] text-navy-muted">Phiếu kết quả khổ A4</p>
                      </div>
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setExportOpen(false);
                        onExportJson();
                      }}
                      className="mt-0.5 flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-left text-xs text-navy transition-colors hover:bg-sky-soft"
                    >
                      <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-navy/15 bg-sky-pastel/60 text-navy">
                        <Code size={15} weight="duotone" />
                      </div>
                      <div>
                        <p className="font-semibold text-navy">Tải dữ liệu JSON</p>
                        <p className="text-[10.5px] text-navy-muted">Log cấu trúc API đầy đủ</p>
                      </div>
                    </button>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          )}

          {/* History Button */}
          <motion.button
            type="button"
            whileTap={{ scale: 0.97 }}
            onClick={onOpenHistory}
            className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg border-[1.5px] border-navy/20 bg-white px-2.5 py-1.5 text-xs font-semibold text-navy shadow-[0_2px_0_0_rgba(41,62,80,0.08)] transition-colors hover:bg-cream-subtle"
          >
            <ClockCounterClockwise size={15} weight="bold" className="text-coral" />
            <span className="hidden sm:inline">Lịch sử</span>
            {historyCount > 0 && (
              <span className="rounded-md bg-coral px-1.5 py-0.5 font-mono text-[10px] font-semibold text-cream tabular-nums">
                {historyCount}
              </span>
            )}
          </motion.button>
        </div>
      </div>
    </header>
  );
}

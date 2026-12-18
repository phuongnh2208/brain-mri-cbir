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
    <header className="sticky top-0 z-30 border-b border-gray-200 bg-white/95 backdrop-blur-md">
      <div className="mx-auto flex h-14 max-w-[1440px] items-center justify-between gap-3 px-4 sm:px-6 lg:px-8">
        {/* Brand (nowrap, no line-wrap clutter) */}
        <div className="flex min-w-0 items-center gap-2.5">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-gray-200 bg-gray-50 text-blue-700">
            <Scan size={18} weight="bold" />
          </div>
          <div className="flex min-w-0 items-baseline gap-2">
            <h1 className="whitespace-nowrap text-[15px] font-semibold tracking-tight text-gray-900">
              Brain MRI CBIR
            </h1>
            <span className="hidden text-xs text-gray-300 xl:inline">/</span>
            <span className="hidden truncate text-xs text-gray-500 xl:inline">
              Phân lớp, Phân đoạn &amp; Truy xuất Ảnh Tương tự
            </span>
          </div>
        </div>

        {/* Right Controls (compact, single-line) */}
        <div className="flex shrink-0 items-center gap-2">
          {/* Model Status */}
          <div
            title={health?.message || 'Trạng thái dịch vụ suy luận'}
            className="hidden items-center gap-1.5 whitespace-nowrap rounded-md border border-gray-200 bg-gray-50 px-2.5 py-1.5 text-xs font-medium text-gray-700 sm:flex"
          >
            <span
              className={`h-2 w-2 shrink-0 rounded-full ${
                isLive ? 'bg-emerald-600' : 'bg-amber-500'
              }`}
            />
            <HardDrives size={14} weight="regular" className="text-gray-500" />
            <span>{isLive ? 'Model Live' : 'Mock Mode'}</span>
          </div>

          {/* Export Dropdown ("Xuất báo cáo") */}
          {result && (
            <div ref={dropdownRef} className="relative">
              <motion.button
                type="button"
                whileTap={{ scale: 0.97 }}
                onClick={() => setExportOpen((v) => !v)}
                className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-md border border-blue-200 bg-blue-50/70 px-2.5 py-1.5 text-xs font-medium text-blue-800 transition-colors hover:border-blue-300 hover:bg-blue-50"
              >
                <Export size={15} weight="regular" />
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
                    className="absolute right-0 mt-1.5 w-52 overflow-hidden rounded-lg border border-gray-200 bg-white py-1 shadow-lg"
                  >
                    <button
                      type="button"
                      onClick={() => {
                        setExportOpen(false);
                        onPrintPdf();
                      }}
                      className="flex w-full items-center gap-2.5 px-3 py-2 text-left text-xs text-gray-700 transition-colors hover:bg-gray-50 hover:text-gray-900"
                    >
                      <Printer size={15} weight="duotone" className="text-blue-700" />
                      <div>
                        <p className="font-medium">In / Lưu báo cáo PDF</p>
                        <p className="text-[10.5px] text-gray-400">Phiếu kết quả khổ A4</p>
                      </div>
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setExportOpen(false);
                        onExportJson();
                      }}
                      className="flex w-full items-center gap-2.5 px-3 py-2 text-left text-xs text-gray-700 transition-colors hover:bg-gray-50 hover:text-gray-900"
                    >
                      <Code size={15} weight="duotone" className="text-gray-600" />
                      <div>
                        <p className="font-medium">Tải dữ liệu JSON</p>
                        <p className="text-[10.5px] text-gray-400">Log cấu trúc API đầy đủ</p>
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
            className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-md border border-gray-200 bg-white px-2.5 py-1.5 text-xs font-medium text-gray-700 transition-colors hover:border-gray-300 hover:bg-gray-50"
          >
            <ClockCounterClockwise size={15} weight="regular" />
            <span className="hidden sm:inline">Lịch sử</span>
            {historyCount > 0 && (
              <span className="rounded bg-gray-900 px-1.5 py-0.2 font-mono text-[10px] font-medium text-white tabular-nums">
                {historyCount}
              </span>
            )}
          </motion.button>
        </div>
      </div>
    </header>
  );
}

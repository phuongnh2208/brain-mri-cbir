import React from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { ClockCounterClockwise, Trash, X } from '@phosphor-icons/react';

export function HistoryDrawer({ open, history, onClose, onSelectItem, onClear }) {
  return (
    <AnimatePresence>
      {open && (
        <>
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.18 }}
            onClick={onClose}
            className="fixed inset-0 z-40 bg-navy/40 backdrop-blur-xs"
          />
          <motion.aside
            initial={{ x: '100%' }}
            animate={{ x: 0 }}
            exit={{ x: '100%' }}
            transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
            className="fixed top-0 right-0 z-50 flex h-full w-full max-w-sm flex-col border-l-2 border-navy bg-cream shadow-2xl"
          >
            <div className="flex items-center justify-between border-b-[1.5px] border-navy/15 bg-marigold/45 px-5 py-3.5">
              <div>
                <h3 className="text-sm font-bold text-navy">Lịch sử phân tích</h3>
                <p className="text-xs font-medium text-navy-muted">
                  Các lượt chạy trong phiên hiện tại
                </p>
              </div>
              <button
                type="button"
                onClick={onClose}
                className="rounded-lg border border-navy/15 bg-white p-1.5 text-navy-muted transition-colors hover:border-coral hover:bg-coral-soft hover:text-coral"
              >
                <X size={18} weight="bold" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-4">
              {history.length === 0 ? (
                <div className="flex h-52 flex-col items-center justify-center rounded-xl border-[1.5px] border-dashed border-navy/20 bg-white/70 p-4 text-center">
                  <div className="mb-2.5 flex h-11 w-11 items-center justify-center rounded-xl border border-navy/15 bg-sky-pastel/55 text-navy">
                    <ClockCounterClockwise size={24} weight="duotone" />
                  </div>
                  <p className="text-xs font-bold text-navy">Chưa có lượt phân tích nào</p>
                  <p className="mt-1 text-[11px] text-navy-muted">
                    Kết quả các ca đã chạy sẽ tự động lưu tại đây.
                  </p>
                </div>
              ) : (
                <div className="space-y-2.5">
                  {history.map((entry) => (
                    <button
                      key={entry.id}
                      type="button"
                      onClick={() => {
                        onSelectItem(entry.result);
                        onClose();
                      }}
                      className="flex w-full cursor-pointer items-center gap-3 rounded-xl border-[1.5px] border-navy/18 bg-white p-2.5 text-left transition-all hover:border-coral hover:bg-coral-soft/35 hover:shadow-[0_2px_0_0_#D94E41]"
                    >
                      <img
                        src={entry.result.query?.preview_url}
                        alt={entry.result.query?.filename}
                        className="h-12 w-12 shrink-0 rounded-lg border border-navy/25 bg-navy object-cover"
                      />
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center justify-between gap-2">
                          <p className="truncate text-xs font-bold text-navy">
                            {entry.result.classification?.short_vi}
                          </p>
                          <span className="shrink-0 rounded bg-coral-soft px-1.5 py-0.5 font-mono text-[10px] font-bold text-coral tabular-nums">
                            {(entry.result.classification?.confidence * 100).toFixed(0)}%
                          </span>
                        </div>
                        <p className="mt-0.5 truncate font-mono text-[10.5px] text-navy-muted">
                          {entry.result.query?.filename}
                        </p>
                        <p className="mt-0.5 font-mono text-[10px] font-medium text-navy/70 tabular-nums">
                          Mode {entry.result.cbir?.effective_mode} · Top-{entry.result.cbir?.top_k}{' '}
                          · {entry.timestamp}
                        </p>
                      </div>
                    </button>
                  ))}
                </div>
              )}
            </div>

            {history.length > 0 && (
              <div className="border-t-[1.5px] border-navy/15 bg-cream-subtle/70 p-4">
                <button
                  type="button"
                  onClick={onClear}
                  className="flex w-full cursor-pointer items-center justify-center gap-1.5 rounded-xl border-[1.5px] border-navy/20 bg-white py-2 text-xs font-bold text-navy transition-colors hover:border-coral hover:bg-coral-soft hover:text-coral"
                >
                  <Trash size={14} weight="bold" />
                  Xóa lịch sử phiên
                </button>
              </div>
            )}
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
}

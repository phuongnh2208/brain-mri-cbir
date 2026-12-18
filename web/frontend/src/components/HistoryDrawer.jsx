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
            className="fixed inset-0 z-40 bg-gray-900/30 backdrop-blur-xs"
          />
          <motion.aside
            initial={{ x: '100%' }}
            animate={{ x: 0 }}
            exit={{ x: '100%' }}
            transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
            className="fixed top-0 right-0 z-50 flex h-full w-full max-w-sm flex-col border-l border-gray-200 bg-white shadow-xl"
          >
            <div className="flex items-center justify-between border-b border-gray-200 px-5 py-3.5">
              <div>
                <h3 className="text-sm font-semibold text-gray-900">Lịch sử phân tích</h3>
                <p className="text-xs text-gray-500">Các lượt chạy trong phiên hiện tại</p>
              </div>
              <button
                type="button"
                onClick={onClose}
                className="rounded-md p-1.5 text-gray-400 transition-colors hover:bg-gray-100 hover:text-gray-700"
              >
                <X size={18} />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto p-4">
              {history.length === 0 ? (
                <div className="flex h-48 flex-col items-center justify-center text-center text-gray-400">
                  <ClockCounterClockwise size={28} weight="light" className="mb-2" />
                  <p className="text-xs font-medium text-gray-500">Chưa có lượt phân tích nào</p>
                </div>
              ) : (
                <div className="space-y-2">
                  {history.map((entry) => (
                    <button
                      key={entry.id}
                      type="button"
                      onClick={() => {
                        onSelectItem(entry.result);
                        onClose();
                      }}
                      className="flex w-full items-center gap-3 rounded-lg border border-gray-200 bg-white p-2.5 text-left transition-colors hover:border-blue-300 hover:bg-gray-50"
                    >
                      <img
                        src={entry.result.query?.preview_url}
                        alt={entry.result.query?.filename}
                        className="h-11 w-11 shrink-0 rounded-md bg-black object-cover"
                      />
                      <div className="min-w-0 flex-1">
                        <p className="truncate text-xs font-semibold text-gray-900 tabular-nums">
                          {entry.result.classification?.short_vi} ·{' '}
                          {(entry.result.classification?.confidence * 100).toFixed(0)}%
                        </p>
                        <p className="truncate font-mono text-[10.5px] text-gray-500">
                          {entry.result.query?.filename}
                        </p>
                        <p className="mt-0.5 font-mono text-[10px] text-gray-400 tabular-nums">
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
              <div className="border-t border-gray-200 p-4">
                <button
                  type="button"
                  onClick={onClear}
                  className="flex w-full items-center justify-center gap-1.5 rounded-lg border border-gray-200 py-2 text-xs font-medium text-gray-600 transition-colors hover:border-red-200 hover:bg-red-50 hover:text-red-700"
                >
                  <Trash size={14} />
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

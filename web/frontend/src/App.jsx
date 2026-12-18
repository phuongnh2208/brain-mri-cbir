import React, { useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  ArrowRight,
  ChartBarHorizontal,
  Info,
  MagnifyingGlass,
  Stack,
  WarningCircle,
} from '@phosphor-icons/react';
import { CbirGrid } from './components/CbirGrid.jsx';
import { ClassificationCard } from './components/ClassificationCard.jsx';
import { CompareModal } from './components/CompareModal.jsx';
import { Header } from './components/Header.jsx';
import { HistoryDrawer } from './components/HistoryDrawer.jsx';
import { MriViewer } from './components/MriViewer.jsx';
import { PrintReport } from './components/PrintReport.jsx';
import { QueryPanel } from './components/QueryPanel.jsx';
import { fetchHealth, fetchSamples, runPredict } from './lib/api.js';

const DEFAULT_DISCLAIMER =
  'Hệ thống chỉ phục vụ mục đích học tập và nghiên cứu thực nghiệm, không dùng để chẩn đoán hoặc điều trị y khoa.';

export default function App() {
  const [health, setHealth] = useState(null);
  const [samples, setSamples] = useState([]);

  const [selectedFile, setSelectedFile] = useState(null);
  const [filePreview, setFilePreview] = useState(null);
  const [selectedSampleId, setSelectedSampleId] = useState(null);
  const [cbirMode, setCbirMode] = useState('C');
  const [topK, setTopK] = useState(5);
  const [uniquePatients, setUniquePatients] = useState(true);
  const [datasetBranch, setDatasetBranch] = useState('figshare');

  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);
  const [compareMatch, setCompareMatch] = useState(null);

  const [history, setHistory] = useState([]);
  const [historyOpen, setHistoryOpen] = useState(false);

  useEffect(() => {
    fetchHealth().then(setHealth).catch(() => {});
    fetchSamples()
      .then((data) => {
        const list = data.samples || [];
        setSamples(list);
        if (list.length > 0) {
          setSelectedSampleId(list[0].id);
        }
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (!selectedFile) {
      setFilePreview(null);
      return;
    }
    const url = URL.createObjectURL(selectedFile);
    setFilePreview(url);
    return () => URL.revokeObjectURL(url);
  }, [selectedFile]);

  const handleSelectFile = (file) => {
    setError(null);
    setSelectedFile(file);
    setSelectedSampleId(null);
  };

  const handleClearFile = () => {
    setSelectedFile(null);
    if (samples.length > 0) {
      setSelectedSampleId(samples[0].id);
    }
  };

  const handleSelectSample = (sample) => {
    setError(null);
    setSelectedFile(null);
    setSelectedSampleId(sample.id);
    if (sample.class_label === 'no_tumor') {
      setDatasetBranch('brisc2025');
    }
  };

  const handleAnalyze = async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await runPredict({
        file: selectedFile,
        sampleId: selectedFile ? null : selectedSampleId,
        cbirMode,
        topK,
        uniquePatients,
        datasetBranch,
      });
      setResult(data);
      setHistory((prev) => [
        {
          id: data.request_id || String(Date.now()),
          timestamp: new Date().toLocaleTimeString('vi-VN', {
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
          }),
          result: data,
        },
        ...prev.slice(0, 14),
      ]);
    } catch (err) {
      setError(err.message || 'Đã xảy ra lỗi khi phân tích ảnh.');
    } finally {
      setLoading(false);
    }
  };

  const handleExportJson = () => {
    if (!result) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `mri_cbir_${result.request_id || 'result'}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handlePrintPdf = () => {
    if (!result) return;
    window.print();
  };

  const disclaimer = result?.disclaimer || health?.disclaimer || DEFAULT_DISCLAIMER;

  return (
    <>
      <div className="flex min-h-screen flex-col print:hidden">
        <Header
          health={health}
          historyCount={history.length}
          onOpenHistory={() => setHistoryOpen(true)}
          result={result}
          onExportJson={handleExportJson}
          onPrintPdf={handlePrintPdf}
        />

      <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 py-4 sm:px-6 lg:px-8">
        <AnimatePresence>
          {error && (
            <motion.div
              initial={{ opacity: 0, y: -6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.18 }}
              className="mb-4 flex items-center gap-2 rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs font-medium text-red-800"
            >
              <WarningCircle size={16} weight="fill" className="shrink-0 text-red-600" />
              <span>{error}</span>
            </motion.div>
          )}
        </AnimatePresence>

        <div className="grid grid-cols-1 items-start gap-5 md:grid-cols-12">
          {/* Left Sticky Input & Controls Column */}
          <div className="md:sticky md:top-[72px] md:col-span-4 lg:col-span-4 xl:col-span-3">
            <div className="mb-2 flex items-center justify-between px-0.5">
              <span className="font-mono text-[10.5px] font-semibold tracking-wider text-gray-500 uppercase">
                Đầu vào &amp; Cấu hình
              </span>
            </div>
            <QueryPanel
              samples={samples}
              selectedFile={selectedFile}
              filePreview={filePreview}
              selectedSampleId={selectedSampleId}
              cbirMode={cbirMode}
              topK={topK}
              uniquePatients={uniquePatients}
              datasetBranch={datasetBranch}
              loading={loading}
              onSelectFile={handleSelectFile}
              onClearFile={handleClearFile}
              onSelectSample={handleSelectSample}
              onChangeCbirMode={setCbirMode}
              onChangeTopK={setTopK}
              onChangeUniquePatients={setUniquePatients}
              onChangeDatasetBranch={setDatasetBranch}
              onAnalyze={handleAnalyze}
            />
          </div>

          {/* Right Output Workspace Column */}
          <div className="space-y-4 md:col-span-8 lg:col-span-8 xl:col-span-9">
            <div className="mb-2 flex items-center justify-between px-0.5">
              <span className="font-mono text-[10.5px] font-semibold tracking-wider text-gray-500 uppercase">
                Kết quả Phân tích &amp; Truy xuất
              </span>
              {result && (
                <span className="font-mono text-[10.5px] text-gray-400">
                  ID: {result.request_id}
                </span>
              )}
            </div>
            <AnimatePresence mode="wait">
              {loading ? (
                <motion.div
                  key="loading"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: 0.18 }}
                  className="grid grid-cols-1 gap-5 xl:grid-cols-12"
                >
                  <div className="h-[510px] animate-pulse rounded-xl border border-gray-200 bg-white p-4 xl:col-span-7">
                    <div className="mb-4 h-4 w-44 rounded bg-gray-100" />
                    <div className="mx-auto aspect-square max-w-[400px] rounded-lg bg-gray-100" />
                  </div>
                  <div className="h-[510px] animate-pulse rounded-xl border border-gray-200 bg-white p-4 xl:col-span-5">
                    <div className="mb-4 h-4 w-36 rounded bg-gray-100" />
                    <div className="h-18 rounded-lg bg-gray-100" />
                    <div className="mt-5 space-y-4">
                      <div className="h-5 rounded bg-gray-100" />
                      <div className="h-5 rounded bg-gray-100" />
                      <div className="h-5 rounded bg-gray-100" />
                    </div>
                  </div>
                </motion.div>
              ) : result ? (
                <motion.div
                  key={result.request_id}
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: 0.22 }}
                  className="space-y-5"
                >
                  <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
                    <div className="xl:col-span-7">
                      <MriViewer result={result} />
                    </div>
                    <div className="xl:col-span-5">
                      <ClassificationCard result={result} />
                    </div>
                  </div>

                  <CbirGrid result={result} onSelectMatch={setCompareMatch} />
                </motion.div>
              ) : (
                <motion.div
                  key="empty"
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
                  className="rounded-xl border border-gray-200 bg-white p-6 sm:p-8"
                >
                  <div className="max-w-xl">
                    <p className="font-mono text-[11px] font-medium tracking-wide text-blue-700 uppercase">
                      Không gian làm việc · 3 Tác vụ
                    </p>
                    <h2 className="mt-1.5 text-xl font-semibold tracking-tight text-gray-900">
                      Hệ thống Phân tích &amp; Truy xuất Ảnh MRI Não Tương tự
                    </h2>
                    <p className="mt-2 text-sm leading-relaxed text-gray-600">
                      Tải lên lát cắt MRI hoặc chọn một ca mẫu ở bảng bên trái để thực hiện đồng
                      thời phân lớp loại khối u, phân đoạn mặt nạ vùng u và tìm kiếm các ca tương
                      tự theo đặc trưng toàn ảnh hoặc vùng ROI.
                    </p>
                  </div>

                  <div className="mt-6 grid grid-cols-1 gap-3 sm:grid-cols-3">
                    <div className="rounded-lg border border-gray-200 bg-gray-50/70 p-3.5">
                      <ChartBarHorizontal size={18} weight="duotone" className="text-blue-700" />
                      <h3 className="mt-2 text-xs font-semibold text-gray-900">
                        Tác vụ A · Phân lớp &amp; XAI
                      </h3>
                      <p className="mt-1 text-xs leading-relaxed text-gray-500">
                        Phân bố xác suất các loại u, cảnh báo độ tin cậy &lt; 70% và bản đồ nhiệt
                        Grad-CAM++.
                      </p>
                    </div>
                    <div className="rounded-lg border border-gray-200 bg-gray-50/70 p-3.5">
                      <Stack size={18} weight="duotone" className="text-blue-700" />
                      <h3 className="mt-2 text-xs font-semibold text-gray-900">
                        Tác vụ B · Phân đoạn ROI
                      </h3>
                      <p className="mt-1 text-xs leading-relaxed text-gray-500">
                        Chồng lớp mask tùy chỉnh độ mờ, trích xuất đường viền contour và khung bao
                        ROI +20%.
                      </p>
                    </div>
                    <div className="rounded-lg border border-gray-200 bg-gray-50/70 p-3.5">
                      <MagnifyingGlass size={18} weight="duotone" className="text-blue-700" />
                      <h3 className="mt-2 text-xs font-semibold text-gray-900">
                        Tác vụ C · Truy xuất CBIR
                      </h3>
                      <p className="mt-1 text-xs leading-relaxed text-gray-500">
                        Tìm kiếm Top-K ca tương tự qua FAISS (Phương án A / B / C) và đối chiếu song
                        song.
                      </p>
                    </div>
                  </div>

                  <div className="mt-6 border-t border-gray-100 pt-5">
                    <motion.button
                      type="button"
                      whileTap={{ scale: 0.985 }}
                      disabled={!selectedSampleId && !selectedFile}
                      onClick={handleAnalyze}
                      className="inline-flex items-center gap-2 rounded-lg bg-blue-700 px-4 py-2.5 text-xs font-semibold text-white transition-colors hover:bg-blue-800 disabled:opacity-50"
                    >
                      Chạy phân tích với ca mẫu đang chọn
                      <ArrowRight size={15} weight="bold" />
                    </motion.button>
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </div>
      </main>

      {/* Fixed Clinical Disclaimer Footer */}
      <footer className="mt-auto border-t border-gray-200 bg-white">
        <div className="mx-auto flex max-w-[1360px] items-center justify-center gap-2 px-4 py-2.5 text-center text-xs text-gray-600 sm:px-6 lg:px-8">
          <Info size={15} weight="regular" className="shrink-0 text-blue-700" />
          <p>{disclaimer}</p>
        </div>
      </footer>

      <CompareModal
        result={result}
        match={compareMatch}
        onClose={() => setCompareMatch(null)}
      />

      <HistoryDrawer
        open={historyOpen}
        history={history}
        onClose={() => setHistoryOpen(false)}
        onSelectItem={(res) => setResult(res)}
        onClear={() => setHistory([])}
      />
    </div>

    <PrintReport result={result} disclaimer={disclaimer} />
    </>
  );
}

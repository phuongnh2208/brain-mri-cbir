import React, { useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  ArrowRight,
  ChartBarHorizontal,
  Database,
  Info,
  MagnifyingGlass,
  Sparkle,
  Stack,
  Timer,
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

const MODE_SHORT = {
  A: 'Mode A · Toàn ảnh',
  B: 'Mode B · Vùng u ROI',
  C: 'Mode C · Hybrid',
};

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
  const activeSample = !selectedFile
    ? samples.find((s) => s.id === selectedSampleId) || null
    : null;
  const previewSrc = selectedFile ? filePreview : activeSample?.image_url;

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

        <main className="mx-auto w-full max-w-[1460px] flex-1 px-4 py-5 sm:px-6 lg:px-8">
          <AnimatePresence>
            {error && (
              <motion.div
                initial={{ opacity: 0, y: -6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -6 }}
                transition={{ duration: 0.18 }}
                className="mb-4 flex items-center gap-2.5 rounded-xl border-[1.5px] border-coral bg-coral-soft px-4 py-3 text-xs font-semibold text-navy shadow-xs"
              >
                <WarningCircle size={18} weight="fill" className="shrink-0 text-coral" />
                <span>{error}</span>
              </motion.div>
            )}
          </AnimatePresence>

          <div className="grid grid-cols-1 items-start gap-5 md:grid-cols-12">
            {/* Left Sticky Input & Controls Column */}
            <div className="md:sticky md:top-[78px] md:col-span-4 lg:col-span-4 xl:col-span-3">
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
            <div className="space-y-5 md:col-span-8 lg:col-span-8 xl:col-span-9">
              <AnimatePresence mode="wait">
                {loading ? (
                  <motion.div
                    key="loading"
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    exit={{ opacity: 0 }}
                    transition={{ duration: 0.18 }}
                    className="space-y-4"
                  >
                    <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
                      <div className="h-16 animate-pulse rounded-xl border-[1.5px] border-navy/15 bg-coral-soft/50" />
                      <div className="h-16 animate-pulse rounded-xl border-[1.5px] border-navy/15 bg-sky-pastel/40" />
                      <div className="h-16 animate-pulse rounded-xl border-[1.5px] border-navy/15 bg-sage/40" />
                      <div className="h-16 animate-pulse rounded-xl border-[1.5px] border-navy/15 bg-marigold/40" />
                    </div>
                    <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
                      <div className="studio-card h-[520px] animate-pulse p-5 xl:col-span-7">
                        <div className="mb-4 h-5 w-48 rounded-md bg-sky-pastel/45" />
                        <div className="mx-auto aspect-square max-w-[400px] rounded-xl bg-cream-subtle" />
                      </div>
                      <div className="studio-card h-[520px] animate-pulse p-5 xl:col-span-5">
                        <div className="mb-4 h-5 w-40 rounded-md bg-coral-pastel/35" />
                        <div className="h-20 rounded-xl bg-sage-soft" />
                        <div className="mt-6 space-y-4">
                          <div className="h-5 rounded-md bg-cream-subtle" />
                          <div className="h-5 rounded-md bg-cream-subtle" />
                          <div className="h-5 rounded-md bg-cream-subtle" />
                        </div>
                      </div>
                    </div>
                  </motion.div>
                ) : result ? (
                  <motion.div
                    key={result.request_id}
                    initial={{ opacity: 0, y: 4 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0 }}
                    transition={{ duration: 0.22 }}
                    className="space-y-5"
                  >
                    {/* New UI Executive 4-Color KPI Summary Ribbon */}
                    <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
                      <div className="rounded-xl border-[1.5px] border-navy/18 bg-coral-soft/85 px-3.5 py-2.5 shadow-2xs">
                        <div className="flex items-center justify-between">
                          <span className="font-mono text-[10px] font-bold tracking-wide text-coral uppercase">
                            Chẩn đoán AI
                          </span>
                          <ChartBarHorizontal size={14} weight="bold" className="text-coral" />
                        </div>
                        <p className="mt-1 truncate text-sm font-bold text-navy">
                          {result.classification?.short_vi || result.classification?.predicted_label_vi}
                        </p>
                        <p className="font-mono text-[11px] font-semibold text-navy-muted tabular-nums">
                          Độ tin cậy: {((result.classification?.confidence || 0) * 100).toFixed(1)}%
                        </p>
                      </div>

                      <div className="rounded-xl border-[1.5px] border-navy/18 bg-sky-pastel/50 px-3.5 py-2.5 shadow-2xs">
                        <div className="flex items-center justify-between">
                          <span className="font-mono text-[10px] font-bold tracking-wide text-navy uppercase">
                            Phân đoạn ROI
                          </span>
                          <Stack size={14} weight="bold" className="text-navy" />
                        </div>
                        <p className="mt-1 text-sm font-bold text-navy tabular-nums">
                          {result.segmentation?.tumor_area_pct?.toFixed(2) ?? '0.00'}% diện tích
                        </p>
                        <p className="truncate font-mono text-[11px] font-medium text-navy-muted">
                          {result.segmentation?.no_tumor_gate_triggered
                            ? 'No-Tumor Gate kích hoạt'
                            : result.segmentation?.has_tumor
                              ? 'Khung bao ROI +20%'
                              : 'Không phát hiện vùng u'}
                        </p>
                      </div>

                      <div className="rounded-xl border-[1.5px] border-navy/18 bg-sage/45 px-3.5 py-2.5 shadow-2xs">
                        <div className="flex items-center justify-between">
                          <span className="font-mono text-[10px] font-bold tracking-wide text-navy uppercase">
                            Truy xuất CBIR
                          </span>
                          <Database size={14} weight="bold" className="text-navy" />
                        </div>
                        <p className="mt-1 truncate text-sm font-bold text-navy">
                          {MODE_SHORT[result.cbir?.effective_mode] || 'CBIR'}
                        </p>
                        <p className="font-mono text-[11px] font-medium text-navy-muted">
                          Top-{result.cbir?.results?.length || topK} ·{' '}
                          {result.cbir?.unique_patients ? 'Unique PID' : 'Mọi lát cắt'}
                        </p>
                      </div>

                      <div className="rounded-xl border-[1.5px] border-navy/18 bg-marigold/50 px-3.5 py-2.5 shadow-2xs">
                        <div className="flex items-center justify-between">
                          <span className="font-mono text-[10px] font-bold tracking-wide text-navy uppercase">
                            Hiệu năng phiên
                          </span>
                          <Timer size={14} weight="bold" className="text-navy" />
                        </div>
                        <p className="mt-1 font-mono text-sm font-bold text-navy tabular-nums">
                          {result.latency_ms?.total ?? 0} ms
                        </p>
                        <p className="truncate font-mono text-[10.5px] font-medium text-navy-muted">
                          ID: {result.request_id}
                        </p>
                      </div>
                    </div>

                    {/* Main Viewer + Classification Grid */}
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
                    className="studio-card overflow-hidden"
                  >
                    {/* Editorial Studio Hero Top Band */}
                    <div className="border-b-[1.5px] border-navy/12 bg-gradient-to-r from-sky-pastel/50 via-cream to-marigold/35 px-6 py-5 sm:px-8">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="inline-flex items-center gap-1.5 rounded-full border border-navy/20 bg-coral px-3 py-0.5 font-mono text-[10.5px] font-bold tracking-wide text-cream uppercase">
                          <Sparkle size={12} weight="fill" />
                          Không gian làm việc · 3 Tác vụ
                        </span>
                        <span className="rounded-full border border-navy/15 bg-white/90 px-2.5 py-0.5 font-mono text-[10.5px] font-semibold text-navy">
                          {datasetBranch === 'brisc2025' ? 'Nhánh BRISC (4 lớp)' : 'Nhánh Figshare (3 lớp)'}
                        </span>
                      </div>
                      <h2 className="mt-2.5 text-xl font-bold tracking-tight text-navy sm:text-2xl">
                        Hệ thống Phân tích &amp; Truy xuất Ảnh MRI Não Tương tự
                      </h2>
                      <p className="mt-1.5 max-w-2xl text-sm leading-relaxed text-navy-muted">
                        Tải lên lát cắt MRI hoặc chọn nhanh một ca mẫu ở cột trái để thực hiện đồng
                        thời phân lớp loại khối u, phân đoạn mặt nạ vùng u và truy xuất các ca bệnh
                        tương tự qua FAISS.
                      </p>
                    </div>

                    <div className="p-6 sm:p-8">
                      {/* Hero Grid: 3 Color-Blocked Task Cards + Live Selected Sample Card */}
                      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
                        <div className="space-y-3.5 lg:col-span-8">
                          <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-3">
                            {/* Task A Card - Coral Red */}
                            <div className="rounded-xl border-[1.5px] border-navy/18 bg-coral-soft/75 p-4">
                              <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-navy/20 bg-coral text-cream">
                                <ChartBarHorizontal size={17} weight="bold" />
                              </div>
                              <p className="mt-2.5 font-mono text-[10px] font-bold text-coral uppercase">
                                Tác vụ A
                              </p>
                              <h3 className="mt-0.5 text-xs font-bold text-navy">
                                Phân lớp &amp; XAI
                              </h3>
                              <p className="mt-1.5 text-xs leading-relaxed text-navy-muted">
                                Phân bố xác suất các loại u, cảnh báo độ tin cậy &lt; 70% và bản đồ
                                nhiệt Grad-CAM++.
                              </p>
                            </div>

                            {/* Task B Card - Sky Pastel */}
                            <div className="rounded-xl border-[1.5px] border-navy/18 bg-sky-pastel/50 p-4">
                              <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-navy/20 bg-navy text-cream">
                                <Stack size={17} weight="bold" />
                              </div>
                              <p className="mt-2.5 font-mono text-[10px] font-bold text-navy uppercase">
                                Tác vụ B
                              </p>
                              <h3 className="mt-0.5 text-xs font-bold text-navy">
                                Phân đoạn ROI
                              </h3>
                              <p className="mt-1.5 text-xs leading-relaxed text-navy-muted">
                                Chồng lớp mask khối u cam đỏ, trích xuất đường viền contour và khung
                                bao ROI +20%.
                              </p>
                            </div>

                            {/* Task C Card - Sage Green */}
                            <div className="rounded-xl border-[1.5px] border-navy/18 bg-sage/45 p-4">
                              <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-navy/20 bg-sage-deep text-cream">
                                <MagnifyingGlass size={17} weight="bold" />
                              </div>
                              <p className="mt-2.5 font-mono text-[10px] font-bold text-sage-deep uppercase">
                                Tác vụ C
                              </p>
                              <h3 className="mt-0.5 text-xs font-bold text-navy">
                                Truy xuất CBIR
                              </h3>
                              <p className="mt-1.5 text-xs leading-relaxed text-navy-muted">
                                Tìm kiếm Top-K ca tương tự qua FAISS (Phương án A / B / C) và đối
                                chiếu song song.
                              </p>
                            </div>
                          </div>

                          {/* Action Callout Strip */}
                          <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border-[1.5px] border-navy/18 bg-cream p-4">
                            <div>
                              <p className="text-xs font-bold text-navy">
                                Cấu hình hiện tại: {MODE_SHORT[cbirMode]} · Top-{topK}
                              </p>
                              <p className="mt-0.5 text-[11.5px] text-navy-muted">
                                {uniquePatients
                                  ? 'Đang bật lọc 1 lát cắt đại diện cho mỗi bệnh nhân (Unique PID).'
                                  : 'Đang hiển thị toàn bộ lát cắt tương tự không gom theo PID.'}
                              </p>
                            </div>
                            <motion.button
                              type="button"
                              whileTap={{ scale: 0.985 }}
                              disabled={!selectedSampleId && !selectedFile}
                              onClick={handleAnalyze}
                              className="studio-btn-primary inline-flex cursor-pointer items-center gap-2 rounded-xl px-4 py-2.5 text-xs font-bold disabled:cursor-not-allowed disabled:opacity-50"
                            >
                              Chạy phân tích ngay
                              <ArrowRight size={15} weight="bold" />
                            </motion.button>
                          </div>
                        </div>

                        {/* Live Selected Input Preview Card */}
                        <div className="flex flex-col justify-between rounded-xl border-[1.5px] border-navy/20 bg-cream-subtle/80 p-3.5 lg:col-span-4">
                          <div className="mb-2 flex items-center justify-between">
                            <span className="font-mono text-[10px] font-bold tracking-wide text-navy uppercase">
                              Ảnh đang chọn
                            </span>
                            {activeSample?.tag && (
                              <span className="rounded-md border border-navy/20 bg-marigold px-1.5 py-0.5 font-mono text-[9.5px] font-bold text-navy">
                                CA BIÊN
                              </span>
                            )}
                          </div>

                          <div className="relative mx-auto aspect-square w-full max-w-[200px] overflow-hidden rounded-xl border-[1.5px] border-navy bg-[#0E161E]">
                            {previewSrc ? (
                              <img
                                src={previewSrc}
                                alt="Selected MRI"
                                className="h-full w-full object-cover"
                              />
                            ) : (
                              <div className="flex h-full w-full items-center justify-center font-mono text-xs text-cream/70">
                                {selectedFile ? selectedFile.name : 'Chưa chọn ảnh'}
                              </div>
                            )}
                          </div>

                          <div className="mt-3 rounded-lg border border-navy/15 bg-white px-3 py-2 text-xs">
                            <p className="truncate font-bold text-navy">
                              {selectedFile
                                ? selectedFile.name
                                : activeSample?.label_vi || 'Chọn ca mẫu bên trái'}
                            </p>
                            <p className="mt-0.5 font-mono text-[10.5px] text-navy-muted">
                              {selectedFile
                                ? `${(selectedFile.size / 1024).toFixed(1)} KB · Tệp tải lên`
                                : activeSample
                                  ? `PID: ${activeSample.patient_id}`
                                  : 'Sẵn sàng'}
                            </p>
                          </div>
                        </div>
                      </div>
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          </div>
        </main>

        {/* Grounded Navy Clinical Disclaimer Footer */}
        <footer className="mt-auto border-t-[1.5px] border-navy bg-navy text-cream">
          <div className="mx-auto flex max-w-[1460px] items-center justify-center gap-2.5 px-4 py-3 text-center text-xs sm:px-6 lg:px-8">
            <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-marigold text-navy">
              <Info size={13} weight="bold" />
            </span>
            <p className="font-medium text-cream/95">{disclaimer}</p>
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

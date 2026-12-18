import React, { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  Eye,
  FrameCorners,
  Polygon,
  ShieldCheck,
  Stack,
  Thermometer,
  WarningCircle,
} from '@phosphor-icons/react';

const VIEW_MODES = [
  { id: 'mask', label: 'Chồng Mask', icon: Stack },
  { id: 'contour', label: 'Viền Contour', icon: Polygon },
  { id: 'xai', label: 'Grad-CAM++', icon: Thermometer },
  { id: 'original', label: 'Ảnh gốc', icon: Eye },
];

export function MriViewer({ result }) {
  const canvasRef = useRef(null);
  const [viewMode, setViewMode] = useState('mask');
  const [opacity, setOpacity] = useState(55);
  const [showRoiBox, setShowRoiBox] = useState(true);

  const imageUrl = result?.query?.preview_url;
  const maskUrl = result?.segmentation?.mask_url;
  const hasTumor = Boolean(result?.segmentation?.has_tumor);
  const roiBbox = result?.segmentation?.roi_bbox;
  const paddingRatio = result?.segmentation?.roi_padding_ratio ?? 0.2;
  const heatmapUrl = result?.xai?.heatmap_url;
  const heatmapFocus = result?.xai?.heatmap_focus;

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !imageUrl) return;

    let cancelled = false;
    const ctx = canvas.getContext('2d');
    const size = 512;
    canvas.width = size;
    canvas.height = size;

    const loadImg = (src) =>
      new Promise((resolve, reject) => {
        const img = new Image();
        img.crossOrigin = 'anonymous';
        img.onload = () => resolve(img);
        img.onerror = reject;
        img.src = src;
      });

    async function render() {
      try {
        const baseImg = await loadImg(imageUrl);
        if (cancelled) return;

        ctx.clearRect(0, 0, size, size);
        ctx.drawImage(baseImg, 0, 0, size, size);

        const alpha = opacity / 100;

        if ((viewMode === 'mask' || viewMode === 'contour') && hasTumor && maskUrl && alpha > 0) {
          try {
            const maskImg = await loadImg(maskUrl);
            if (cancelled) return;

            const off = document.createElement('canvas');
            off.width = size;
            off.height = size;
            const octx = off.getContext('2d');
            octx.drawImage(maskImg, 0, 0, size, size);
            const imgData = octx.getImageData(0, 0, size, size);
            const src = imgData.data;

            const outData = octx.createImageData(size, size);
            const dst = outData.data;

            if (viewMode === 'mask') {
              for (let i = 0; i < src.length; i += 4) {
                if (src[i] > 127) {
                  dst[i] = 37;
                  dst[i + 1] = 99;
                  dst[i + 2] = 235;
                  dst[i + 3] = Math.round(255 * alpha);
                }
              }
            } else {
              const isFg = (x, y) => {
                if (x < 0 || y < 0 || x >= size || y >= size) return false;
                return src[(y * size + x) * 4] > 127;
              };
              for (let y = 1; y < size - 1; y++) {
                for (let x = 1; x < size - 1; x++) {
                  if (!isFg(x, y)) continue;
                  const onEdge =
                    !isFg(x - 1, y) ||
                    !isFg(x + 1, y) ||
                    !isFg(x, y - 1) ||
                    !isFg(x, y + 1) ||
                    !isFg(x - 2, y) ||
                    !isFg(x + 2, y) ||
                    !isFg(x, y - 2) ||
                    !isFg(x, y + 2);
                  if (onEdge) {
                    const idx = (y * size + x) * 4;
                    dst[idx] = 96;
                    dst[idx + 1] = 165;
                    dst[idx + 2] = 250;
                    dst[idx + 3] = Math.round(255 * Math.min(1, alpha + 0.3));
                  }
                }
              }
            }

            octx.putImageData(outData, 0, 0);
            ctx.drawImage(off, 0, 0);
          } catch {
            // ignore mask load error
          }
        }

        if (viewMode === 'xai' && alpha > 0) {
          if (heatmapUrl) {
            try {
              const hmImg = await loadImg(heatmapUrl);
              if (!cancelled) {
                ctx.save();
                ctx.globalAlpha = alpha;
                ctx.drawImage(hmImg, 0, 0, size, size);
                ctx.restore();
              }
            } catch {
              // ignore
            }
          } else if (heatmapFocus) {
            const cx = heatmapFocus.cx * size;
            const cy = heatmapFocus.cy * size;
            const r = Math.max(heatmapFocus.rx, heatmapFocus.ry) * size * 1.45;
            const grad = ctx.createRadialGradient(cx, cy, r * 0.08, cx, cy, r);
            grad.addColorStop(0, `rgba(220, 38, 38, ${Math.min(0.9, alpha * 1.1)})`);
            grad.addColorStop(0.35, `rgba(234, 88, 12, ${alpha * 0.85})`);
            grad.addColorStop(0.65, `rgba(234, 179, 8, ${alpha * 0.55})`);
            grad.addColorStop(0.86, `rgba(37, 99, 235, ${alpha * 0.25})`);
            grad.addColorStop(1, 'rgba(37, 99, 235, 0)');

            ctx.save();
            ctx.globalCompositeOperation = 'screen';
            ctx.fillStyle = grad;
            ctx.fillRect(0, 0, size, size);
            ctx.restore();
          }
        }

        if (showRoiBox && hasTumor && roiBbox && viewMode !== 'original') {
          const bw = roiBbox.w * size;
          const bh = roiBbox.h * size;
          const side = Math.max(bw, bh) * (1 + paddingRatio);
          const cx = (roiBbox.x + roiBbox.w / 2) * size;
          const cy = (roiBbox.y + roiBbox.h / 2) * size;
          const rx = Math.max(4, cx - side / 2);
          const ry = Math.max(4, cy - side / 2);
          const rw = Math.min(size - rx - 4, side);
          const rh = Math.min(size - ry - 4, side);

          ctx.save();
          ctx.strokeStyle = 'rgba(250, 204, 21, 0.92)';
          ctx.lineWidth = 1.75;
          ctx.setLineDash([6, 4]);
          ctx.strokeRect(rx, ry, rw, rh);

          ctx.setLineDash([]);
          ctx.fillStyle = 'rgba(17, 24, 39, 0.82)';
          ctx.fillRect(rx, Math.max(4, ry - 20), 82, 18);
          ctx.fillStyle = '#fde047';
          ctx.font = '500 11px "IBM Plex Mono", monospace';
          ctx.fillText('ROI +20%', rx + 6, Math.max(16, ry - 7));
          ctx.restore();
        }
      } catch {
        // ignore
      }
    }

    render();
    return () => {
      cancelled = true;
    };
  }, [imageUrl, maskUrl, hasTumor, roiBbox, paddingRatio, heatmapUrl, heatmapFocus, viewMode, opacity, showRoiBox]);

  return (
    <motion.section
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.28, ease: [0.22, 1, 0.36, 1] }}
      className="rounded-xl border border-gray-200 bg-white p-4"
    >
      {/* Top Toolbar */}
      <div className="mb-3.5 flex flex-wrap items-center justify-between gap-2.5">
        <div>
          <h2 className="text-[13px] font-semibold text-gray-900">
            Trình xem MRI · Phân đoạn &amp; XAI
          </h2>
          <p className="font-mono text-[11px] text-gray-500 tabular-nums">
            {result?.query?.filename} ({result?.query?.width}×{result?.query?.height})
          </p>
        </div>

        {/* Segmented Control */}
        <div className="flex flex-wrap items-center rounded-lg border border-gray-200 bg-gray-100/80 p-0.5">
          {VIEW_MODES.map(({ id, label, icon: Icon }) => {
            const active = viewMode === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setViewMode(id)}
                className={`relative flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium transition-colors ${
                  active ? 'text-gray-900' : 'text-gray-500 hover:text-gray-800'
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="mriViewSegmented"
                    transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
                    className="absolute inset-0 rounded-md bg-white shadow-xs"
                  />
                )}
                <Icon size={14} weight={active ? 'duotone' : 'regular'} className="relative z-10" />
                <span className="relative z-10">{label}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Clinical Viewport */}
      <div className="relative mx-auto aspect-square w-full max-w-[430px] overflow-hidden rounded-lg bg-black ring-1 ring-gray-200">
        <canvas ref={canvasRef} className="h-full w-full object-contain" />

        <div className="pointer-events-none absolute top-2.5 left-2.5 flex flex-wrap gap-1.5">
          <span className="rounded bg-gray-950/80 px-2 py-1 font-mono text-[11px] font-medium text-gray-100 tabular-nums backdrop-blur-xs">
            Diện tích u: {result?.segmentation?.tumor_area_pct?.toFixed(2) ?? '0.00'}%
          </span>
          {result?.segmentation?.no_tumor_gate_triggered && (
            <span className="inline-flex items-center gap-1 rounded bg-emerald-700/90 px-2 py-1 text-[11px] font-medium text-white">
              <ShieldCheck size={13} weight="fill" />
              No-Tumor Gate
            </span>
          )}
        </div>
      </div>

      {/* Bottom Controls */}
      <div className="mt-3.5 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-gray-200 bg-gray-50/70 px-3.5 py-2.5">
        <div className="flex min-w-[180px] flex-1 items-center gap-3">
          <span className="text-xs font-medium text-gray-600 whitespace-nowrap">Độ mờ lớp phủ</span>
          <input
            type="range"
            min={0}
            max={100}
            value={opacity}
            disabled={viewMode === 'original'}
            onChange={(e) => setOpacity(Number(e.target.value))}
            className="clinical-slider flex-1 disabled:opacity-40"
          />
          <span className="w-9 text-right font-mono text-xs font-medium text-gray-700 tabular-nums">
            {opacity}%
          </span>
        </div>

        <button
          type="button"
          disabled={!hasTumor || viewMode === 'original'}
          onClick={() => setShowRoiBox((v) => !v)}
          className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
            showRoiBox && hasTumor && viewMode !== 'original'
              ? 'border-blue-300 bg-blue-50 text-blue-800'
              : 'border-gray-200 bg-white text-gray-600 hover:border-gray-300'
          }`}
        >
          <FrameCorners size={14} weight="regular" />
          Khung ROI +20%
        </button>
      </div>

      {/* Fallback Notice */}
      <AnimatePresence>
        {result?.cbir?.fallback_triggered && (
          <motion.div
            initial={{ opacity: 0, height: 0, marginTop: 0 }}
            animate={{ opacity: 1, height: 'auto', marginTop: 10 }}
            exit={{ opacity: 0, height: 0, marginTop: 0 }}
            transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
            className="overflow-hidden"
          >
            <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2.5 text-xs text-amber-900">
              <WarningCircle size={16} weight="fill" className="mt-0.5 shrink-0 text-amber-600" />
              <div>
                <p className="font-semibold">Tự động chuyển sang Phương án A (Fallback)</p>
                <p className="mt-0.5 text-amber-800">{result.cbir.fallback_reason}</p>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </motion.section>
  );
}

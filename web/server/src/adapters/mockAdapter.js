import crypto from 'crypto';
import fs from 'fs';
import path from 'path';
import { CLASS_META, CONFIG } from '../config.js';

let cachedCatalog = null;

export function loadSampleCatalog() {
  if (cachedCatalog) return cachedCatalog;
  const catalogPath = path.join(CONFIG.samplesDir, 'catalog.json');
  if (!fs.existsSync(catalogPath)) {
    cachedCatalog = [];
    return cachedCatalog;
  }
  cachedCatalog = JSON.parse(fs.readFileSync(catalogPath, 'utf-8'));
  return cachedCatalog;
}

function deterministicFloat(seedStr, salt = 0) {
  const hash = crypto.createHash('sha256').update(`${seedStr}:${salt}`).digest();
  return hash.readUInt32BE(0) / 0xffffffff;
}

const DEMO_CLINICAL_TEMPLATES = {
  glioma: [
    {
      who_grade: 'WHO Grade III–IV (Minh họa)',
      location: 'Thùy trán – đỉnh phải, chất trắng sâu',
      margins: 'Bờ thâm nhiễm không đều, ngấm thuốc viền',
      symptoms: 'Đau đầu tăng dần 6 tuần, yếu nhẹ nửa người đối bên, cơn động kinh cục bộ.',
      management: 'Phẫu thuật lấy tối đa khối u an toàn kèm xạ trị và hóa trị bổ trợ (Stupp protocol — tham khảo).',
    },
    {
      who_grade: 'WHO Grade II–III (Minh họa)',
      location: 'Thùy thái dương trái',
      margins: 'Ranh giới mờ, phù não quanh u mức độ vừa',
      symptoms: 'Rối loạn ngôn ngữ thoáng qua, đau đầu vùng thái dương, buồn nôn buổi sáng.',
      management: 'Sinh thiết định vị xác nhận mô bệnh học, hội chẩn đa chuyên khoa thần kinh – ung bướu.',
    },
  ],
  meningioma: [
    {
      who_grade: 'WHO Grade I (Minh họa)',
      location: 'Ngoài trục, vùng lồi bán cầu phải (bám màng cứng)',
      margins: 'Ranh giới rõ, ngấm thuốc đồng nhất, dấu hiệu đuôi màng cứng (dural tail)',
      symptoms: 'Đau đầu âm ỉ kéo dài 4 tháng, không có dấu hiệu thần kinh khu trú rõ rệt.',
      management: 'Phẫu thuật cắt bỏ hoàn toàn khối u (Simpson Grade I–II) hoặc theo dõi MRI định kỳ.',
    },
    {
      who_grade: 'WHO Grade I–II (Minh họa)',
      location: 'Cạnh đường giữa liềm đại não',
      margins: 'Bờ đều, chèn ép nhu mô não lân cận không xâm lấn sâu',
      symptoms: 'Tê bì chi dưới đối bên, đau đầu nhẹ vùng đỉnh.',
      management: 'Đánh giá chỉ định phẫu thuật vi phẫu hoặc xạ phẫu định vị (SRS) tùy kích thước.',
    },
  ],
  pituitary: [
    {
      who_grade: 'Pituitary Macroadenoma (Lành tính — Minh họa)',
      location: 'Vùng hố yên – trên yên, sát giao thoa thị giác',
      margins: 'Ranh giới rõ, dạng khối đồng nhất trong hố yên',
      symptoms: 'Giảm thị lực ngoại biên (bán manh thái dương hai bên), đau đầu vùng trán.',
      management: 'Phẫu thuật nội soi qua xoang bướm (Transsphenoidal) kết hợp đánh giá nội tiết tuyến yên.',
    },
    {
      who_grade: 'Pituitary Adenoma (Lành tính — Minh họa)',
      location: 'Nội hố yên, lệch nhẹ sang trái',
      margins: 'Bờ rõ, ít chèn ép cấu trúc xoang hang',
      symptoms: 'Rối loạn nội tiết nhẹ, mệt mỏi kéo dài, đau đầu vùng ổ mắt.',
      management: 'Điều trị nội khoa chuyên khoa Nội tiết hoặc theo dõi MRI tuyến yên mỗi 6–12 tháng.',
    },
  ],
  no_tumor: [
    {
      who_grade: 'Không ghi nhận tổn thương choán chỗ (Minh họa)',
      location: 'Nhu mô não hai bán cầu, đường giữa cân đối',
      margins: 'Không thấy khối bất thường ngấm thuốc sau tiêm tương phản',
      symptoms: 'Chụp tầm soát đau đầu căng cơ / kiểm tra định kỳ.',
      management: 'Không có chỉ định can thiệp ngoại thần kinh; tiếp tục theo dõi lâm sàng thường quy.',
    },
  ],
};

function buildDemoClinicalRecord(item) {
  const templates = DEMO_CLINICAL_TEMPLATES[item.class_label] || DEMO_CLINICAL_TEMPLATES.glioma;
  const tplIdx = Math.floor(deterministicFloat(item.patient_id, 91) * templates.length);
  const tpl = templates[tplIdx];

  const ageBrackets = ['30–34 tuổi', '35–39 tuổi', '40–44 tuổi', '45–49 tuổi', '50–54 tuổi', '55–59 tuổi', '60–64 tuổi'];
  const ageGroup = ageBrackets[Math.floor(deterministicFloat(item.patient_id, 92) * ageBrackets.length)];
  const sex = deterministicFloat(item.patient_id, 93) > 0.5 ? 'Nam' : 'Nữ';
  const shortCode = item.patient_id.replace(/[^a-zA-Z0-9]/g, '').slice(-6).toUpperCase();

  return {
    is_demo: true,
    case_code: `EMR-DEMO-${shortCode}`,
    deidentification_status: 'Đã ẩn danh hóa (Chuẩn HL7 FHIR · Demo)',
    demo_notice:
      'Dữ liệu lâm sàng bên dưới chỉ mang tính chất minh họa (Demo) giao diện tích hợp hồ sơ bệnh án điện tử EMR/HIS, không phải hồ sơ thật của bộ dữ liệu Figshare/BRISC.',
    demographics: {
      age_group: ageGroup,
      sex,
    },
    pathology: {
      diagnosis_vi: CLASS_META[item.class_label]?.labelVi || item.class_label,
      who_grade: tpl.who_grade,
      location: tpl.location,
      margins: tpl.margins,
    },
    clinical_presentation: tpl.symptoms,
    management_summary: tpl.management,
  };
}

function buildSyntheticMaskSvgDataUrl(bbox) {
  const cx = ((bbox.x + bbox.w / 2) * 512).toFixed(1);
  const cy = ((bbox.y + bbox.h / 2) * 512).toFixed(1);
  const rx = ((bbox.w / 2) * 512).toFixed(1);
  const ry = ((bbox.h / 2) * 512).toFixed(1);
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 512 512">
    <rect width="512" height="512" fill="black"/>
    <ellipse cx="${cx}" cy="${cy}" rx="${rx}" ry="${ry}" fill="white"/>
  </svg>`;
  return `data:image/svg+xml;base64,${Buffer.from(svg).toString('base64')}`;
}

export const mockAdapter = {
  async getHealth() {
    const catalog = loadSampleCatalog();
    return {
      status: 'ok',
      mode: 'mock',
      ready_for_model: true,
      message: 'Đang chạy chế độ Mock chuẩn API — sẵn sàng kết nối FastAPI model bất cứ lúc nào.',
      device: 'CPU (Mock Mode)',
      vram_allocated_gb: 0,
      vram_total_gb: 6.0,
      loaded_models: {
        classifier: 'Pending (Chờ gắn checkpoint Tác vụ A)',
        segmenter: 'Pending (Chờ gắn checkpoint Tác vụ B)',
        cbir_index: `Mock Gallery (${catalog.length} ca mẫu Figshare/BRISC)`,
      },
      python_endpoint_target: CONFIG.pythonApiUrl,
      disclaimer: CONFIG.disclaimer,
    };
  },

  async predict({ file, sampleId, cbirMode = 'C', topK = 5, uniquePatients = true, datasetBranch = 'figshare' }) {
    // Small realistic delay for smooth UI loading state
    await new Promise((r) => setTimeout(r, 380));

    const catalog = loadSampleCatalog();
    const requestId = `mock_${crypto.randomBytes(4).toString('hex')}`;
    const sample = sampleId ? catalog.find((item) => item.id === sampleId) : null;

    if (sampleId && !sample) {
      const err = new Error(`Không tìm thấy ảnh mẫu "${sampleId}".`);
      err.status = 404;
      throw err;
    }

    const seedKey = sample
      ? sample.id
      : crypto.createHash('sha256').update(file.buffer).digest('hex').slice(0, 16);

    const classes =
      datasetBranch === 'brisc2025'
        ? ['glioma', 'meningioma', 'pituitary', 'no_tumor']
        : ['glioma', 'meningioma', 'pituitary'];

    // Determine predicted class
    let predictedClass = sample?.class_label || classes[Math.floor(deterministicFloat(seedKey, 1) * classes.length)];
    if (!classes.includes(predictedClass)) {
      predictedClass = classes[0];
    }

    // Build realistic probabilities
    // Make 'figshare_718' intentionally demonstrate Low-Confidence Warning (< 0.70)
    const isLowConfDemo = sample?.id === 'figshare_718';
    const topProb = isLowConfDemo
      ? 0.642
      : predictedClass === 'no_tumor'
        ? 0.928
        : Number((0.83 + deterministicFloat(seedKey, 2) * 0.13).toFixed(3));

    const remaining = Math.max(0.001, 1 - topProb);
    const otherClasses = classes.filter((c) => c !== predictedClass);
    const rawWeights = otherClasses.map((_, idx) => 0.2 + deterministicFloat(seedKey, 10 + idx));
    const weightSum = rawWeights.reduce((a, b) => a + b, 0);

    const probabilities = classes
      .map((cls) => {
        if (cls === predictedClass) {
          return {
            class: cls,
            label_vi: CLASS_META[cls].labelVi,
            short_vi: CLASS_META[cls].shortVi,
            prob: Number(topProb.toFixed(4)),
          };
        }
        const idx = otherClasses.indexOf(cls);
        const prob = (remaining * rawWeights[idx]) / weightSum;
        return {
          class: cls,
          label_vi: CLASS_META[cls].labelVi,
          short_vi: CLASS_META[cls].shortVi,
          prob: Number(prob.toFixed(4)),
        };
      })
      .sort((a, b) => b.prob - a.prob);

    const confidence = probabilities[0].prob;
    const lowConfidenceWarning = confidence < CONFIG.lowConfidenceThreshold;

    // Segmentation & No-Tumor Gate
    let tumorAreaPct = sample
      ? sample.tumor_area_pct
      : predictedClass === 'no_tumor'
        ? 0.04
        : Number((2.4 + deterministicFloat(seedKey, 3) * 5.8).toFixed(2));

    let roiBbox = sample
      ? sample.roi_bbox
      : predictedClass === 'no_tumor'
        ? null
        : {
            x: Number((0.28 + deterministicFloat(seedKey, 4) * 0.24).toFixed(4)),
            y: Number((0.26 + deterministicFloat(seedKey, 5) * 0.24).toFixed(4)),
            w: Number((0.16 + deterministicFloat(seedKey, 6) * 0.1).toFixed(4)),
            h: Number((0.16 + deterministicFloat(seedKey, 7) * 0.1).toFixed(4)),
          };

    const noTumorProb = probabilities.find((p) => p.class === 'no_tumor')?.prob || 0;
    const noTumorGateTriggered =
      datasetBranch === 'brisc2025' &&
      noTumorProb > CONFIG.noTumorGateProbThreshold &&
      tumorAreaPct < CONFIG.noTumorGateAreaThreshold;

    if (noTumorGateTriggered || predictedClass === 'no_tumor') {
      tumorAreaPct = 0;
      roiBbox = null;
    }

    const hasTumor = tumorAreaPct >= CONFIG.roiFallbackAreaThreshold && Boolean(roiBbox);
    const maskUrl = !hasTumor
      ? null
      : sample?.mask_url || buildSyntheticMaskSvgDataUrl(roiBbox);

    // Fallback logic for CBIR Mode B / C
    let effectiveMode = cbirMode;
    let fallbackTriggered = false;
    let fallbackReason = null;

    if ((cbirMode === 'B' || cbirMode === 'C') && !hasTumor) {
      effectiveMode = 'A';
      fallbackTriggered = true;
      fallbackReason = noTumorGateTriggered
        ? 'Cổng No-Tumor Gate kích hoạt (P(No Tumor) > 85%, diện tích mask < 0,15%) — tự động chuyển về Phương án A (Toàn ảnh).'
        : 'Mask vùng u rỗng hoặc diện tích < 0,1% diện tích ảnh — tự động Fallback về Phương án A (Toàn ảnh).';
    }

    // Build Top-K CBIR results from catalog (excluding exact query sample)
    const alpha = 0.55;
    const pool = catalog.filter((item) => item.id !== sample?.id);

    const scored = pool.map((item, idx) => {
      const sameClass = item.class_label === predictedClass;
      const baseWhole = sameClass
        ? 0.84 + deterministicFloat(`${seedKey}:${item.id}`, 20 + idx) * 0.12
        : 0.48 + deterministicFloat(`${seedKey}:${item.id}`, 30 + idx) * 0.24;
      const baseRoi = sameClass
        ? 0.86 + deterministicFloat(`${seedKey}:${item.id}`, 40 + idx) * 0.11
        : 0.42 + deterministicFloat(`${seedKey}:${item.id}`, 50 + idx) * 0.22;

      const simWhole = Number(Math.min(0.985, baseWhole).toFixed(4));
      const simRoi = Number(Math.min(0.989, baseRoi).toFixed(4));
      const sim =
        effectiveMode === 'A'
          ? simWhole
          : effectiveMode === 'B'
            ? simRoi
            : Number((alpha * simWhole + (1 - alpha) * simRoi).toFixed(4));

      return {
        image_id: item.id,
        patient_id: item.patient_id,
        class_label: item.class_label,
        class_label_vi: CLASS_META[item.class_label]?.labelVi || item.class_label,
        short_vi: CLASS_META[item.class_label]?.shortVi || item.class_label,
        similarity: sim,
        similarity_whole: simWhole,
        similarity_roi: simRoi,
        plane: item.plane,
        sequence: item.sequence,
        source_dataset: item.source_dataset,
        image_url: item.image_url,
        mask_url: item.mask_url,
        tumor_area_pct: item.tumor_area_pct,
        roi_bbox: item.roi_bbox,
        same_class: sameClass,
        clinical_record: buildDemoClinicalRecord(item),
      };
    });

    scored.sort((a, b) => b.similarity - a.similarity);

    let filtered = scored;
    if (uniquePatients) {
      const seenPids = new Set();
      filtered = scored.filter((item) => {
        if (seenPids.has(item.patient_id)) return false;
        seenPids.add(item.patient_id);
        return true;
      });
    }

    const topResults = filtered.slice(0, topK).map((item, i) => ({
      rank: i + 1,
      ...item,
    }));

    // Preview URL for query
    let previewUrl = sample?.image_url || null;
    if (!previewUrl && file) {
      const mime = file.mimetype && file.mimetype.startsWith('image/') ? file.mimetype : 'image/png';
      previewUrl = `data:${mime};base64,${file.buffer.toString('base64')}`;
    }

    // XAI focus coordinates (centered on tumor ROI if available)
    const heatmapFocus = roiBbox
      ? {
          cx: Number((roiBbox.x + roiBbox.w / 2).toFixed(4)),
          cy: Number((roiBbox.y + roiBbox.h / 2).toFixed(4)),
          rx: Number(Math.max(0.11, roiBbox.w * 0.72).toFixed(4)),
          ry: Number(Math.max(0.11, roiBbox.h * 0.72).toFixed(4)),
        }
      : { cx: 0.5, cy: 0.5, rx: 0.22, ry: 0.22 };

    // Realistic latency breakdown (ms) matching RTX 3050 FP16 target
    const latencyPreprocess = Number((3.2 + deterministicFloat(seedKey, 61) * 1.8).toFixed(1));
    const latencySeg = Number((14.5 + deterministicFloat(seedKey, 62) * 5.2).toFixed(1));
    const latencyEmb = Number((10.8 + deterministicFloat(seedKey, 63) * 3.9).toFixed(1));
    const latencyFaiss = Number((0.9 + deterministicFloat(seedKey, 64) * 0.8).toFixed(1));
    const latencyTotal = Number(
      (latencyPreprocess + latencySeg + latencyEmb + latencyFaiss).toFixed(1)
    );

    return {
      request_id: requestId,
      mode: 'mock',
      model_info: {
        classifier: 'ResNet-50 (Mock Placeholder)',
        segmenter: 'ResNet-50 + U-Net (Mock Placeholder)',
        cbir_index: 'FAISS IndexFlatIP (Mock)',
        dataset_branch: datasetBranch,
      },
      query: {
        filename: sample ? `${sample.id}.png` : file.originalname,
        sample_id: sample?.id || null,
        patient_id: sample?.patient_id || 'UPLOAD_USER',
        width: sample?.width || 512,
        height: sample?.height || 512,
        preview_url: previewUrl,
      },
      classification: {
        predicted_class: predictedClass,
        predicted_label_vi: CLASS_META[predictedClass].labelVi,
        short_vi: CLASS_META[predictedClass].shortVi,
        confidence,
        low_confidence_warning: lowConfidenceWarning,
        low_confidence_threshold: CONFIG.lowConfidenceThreshold,
        probabilities,
      },
      segmentation: {
        has_tumor: hasTumor,
        mask_url: maskUrl,
        tumor_area_pct: tumorAreaPct,
        roi_bbox: roiBbox,
        roi_padding_ratio: 0.2,
        no_tumor_gate_triggered: noTumorGateTriggered,
        threshold_tau: 0.5,
      },
      xai: {
        method: 'Grad-CAM++',
        heatmap_url: null,
        heatmap_focus: heatmapFocus,
      },
      cbir: {
        requested_mode: cbirMode,
        effective_mode: effectiveMode,
        fallback_triggered: fallbackTriggered,
        fallback_reason: fallbackReason,
        alpha,
        unique_patients: uniquePatients,
        top_k: topK,
        results: topResults,
      },
      latency_ms: {
        preprocess: latencyPreprocess,
        segmentation: latencySeg,
        embedding: latencyEmb,
        faiss_search: latencyFaiss,
        total: latencyTotal,
      },
      disclaimer: CONFIG.disclaimer,
    };
  },
};

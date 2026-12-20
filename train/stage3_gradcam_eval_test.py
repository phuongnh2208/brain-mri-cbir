"""Giai đoạn 3.1 — Đánh giá đầy đủ Grad-CAM++ (Legacy vs Corrected) trên 455 ảnh Figshare Test.

Không thay đổi checkpoint, không thay đổi split, không lựa chọn phương pháp trên Test.
Xuất:
- outputs/thesis_experiments/03_scientific_review/gradcam_legacy/
- outputs/thesis_experiments/03_scientific_review/gradcam_corrected/
- outputs/thesis_experiments/03_scientific_review/gradcam_comparison.csv
- Hình đối chiếu: MRI gốc | Ground Truth Mask | Grad-CAM++ Legacy | Grad-CAM++ Corrected
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train.xai import GradCAMPlusPlus, load_run, overlay, prep, read_mask  # noqa: E402
from train.xai_diagnose import RUNS, assert_clean_hooks  # noqa: E402

OUT = ROOT / "outputs/thesis_experiments/03_scientific_review"
LEG_DIR = OUT / "gradcam_legacy"
COR_DIR = OUT / "gradcam_corrected"
FIG_DIR = OUT / "figures"
CLASS_NAMES = {0: "glioma", 1: "meningioma", 2: "pituitary"}


def _subset_metrics(df: pd.DataFrame, mask_bool: np.ndarray, prefix: str) -> dict:
    sub = df[mask_bool]
    n = int(len(sub))
    if n == 0:
        return dict(
            n=0,
            empty_cam_count=0,
            empty_cam_rate=None,
            pointing_game_acc=None,
            energy_in_mask_mean=None,
            mean_tumor_area_ratio=None,
            energy_in_mask_correct=None,
            energy_in_mask_wrong=None,
            n_correct=0,
            n_wrong=0,
        )
    emp = sub[f"{prefix}_empty"].to_numpy(dtype=bool)
    hit = sub[f"{prefix}_hit"].to_numpy(dtype=bool)
    eng = sub[f"{prefix}_energy"].to_numpy(dtype=float)
    area = sub["tumor_area_ratio"].to_numpy(dtype=float)
    cor = sub["is_correct"].to_numpy(dtype=bool)
    return dict(
        n=n,
        empty_cam_count=int(emp.sum()),
        empty_cam_rate=round(float(emp.mean()), 4),
        pointing_game_acc=round(float(hit.mean()), 4),
        energy_in_mask_mean=round(float(eng.mean()), 4),
        mean_tumor_area_ratio=round(float(area.mean()), 4),
        energy_in_mask_correct=round(float(eng[cor].mean()), 4) if cor.any() else None,
        energy_in_mask_wrong=round(float(eng[~cor].mean()), 4) if (~cor).any() else None,
        n_correct=int(cor.sum()),
        n_wrong=int((~cor).sum()),
    )


def _select_visual_cases(df: pd.DataFrame) -> pd.DataFrame:
    """Chọn 6 ca đại diện: 3 lớp đúng (glioma, meningioma, pituitary), 2 ca sai (khác PID), 1 lát fig_103673."""
    picked = []
    # 1 ca đúng / lớp (confidence cao nhất)
    ok = df[df.is_correct].sort_values("conf", ascending=False)
    for c in (0, 1, 2):
        sub = ok[ok.label == c]
        if len(sub):
            picked.append(sub.iloc[0].to_dict() | {"case_group": f"Đúng ({CLASS_NAMES[c]})"})
    # 1 lát giữa của fig_103673
    f103 = df[df.pid == "fig_103673"].sort_values("image_id")
    if len(f103):
        picked.append(f103.iloc[len(f103) // 2].to_dict() | {"case_group": "Sai (fig_103673)"})
    # 2 ca sai khác (khác PID với fig_103673)
    bad = df[(~df.is_correct) & (df.pid != "fig_103673")].sort_values("conf", ascending=False).drop_duplicates("pid")
    for _, r in bad.head(2).iterrows():
        picked.append(r.to_dict() | {"case_group": f"Sai ({CLASS_NAMES[int(r.label)]}→{CLASS_NAMES[int(r.pred)]})"})
    return pd.DataFrame(picked)


def _plot_comparison_grid(model_name: str, cases: pd.DataFrame, cam_cache: dict, save_path: Path) -> None:
    n = len(cases)
    fig, axes = plt.subplots(n, 4, figsize=(13.5, 3.15 * n), squeeze=False)
    col_titles = ["MRI gốc", "Ground Truth Mask", "Grad-CAM++ Legacy", "Grad-CAM++ Corrected"]
    for j, title in enumerate(col_titles):
        axes[0, j].set_title(title, fontsize=11, fontweight="bold", pad=8)

    for i, r in cases.iterrows():
        iid = str(r["image_id"])
        disp, mask, cam_leg, cam_cor = cam_cache[iid]
        gt_name = CLASS_NAMES[int(r["label"])]
        pr_name = CLASS_NAMES[int(r["pred"])]
        conf = float(r["conf"])
        is_ok = bool(r["is_correct"])

        # Col 0: MRI gốc
        axes[i, 0].imshow(disp, cmap="gray")
        axes[i, 0].set_ylabel(f"{r['case_group']}\n{iid}\nPID: {r['pid']}", fontsize=8.5, fontweight="bold")
        axes[i, 0].set_xticks([])
        axes[i, 0].set_yticks([])

        # Col 1: Ground Truth Mask
        axes[i, 1].imshow(disp, cmap="gray")
        axes[i, 1].contour(mask, levels=[0.5], colors=["#00ff66"], linewidths=1.3)
        axes[i, 1].set_xlabel(f"GT={gt_name} | Pred={pr_name} ({conf:.2f})", fontsize=8,
                              color="#1a7f37" if is_ok else "#c53030")
        axes[i, 1].set_xticks([])
        axes[i, 1].set_yticks([])

        # Col 2: Legacy
        axes[i, 2].imshow(overlay(disp, cam_leg))
        axes[i, 2].contour(mask, levels=[0.5], colors=["#ffffff"], linewidths=0.8, linestyles="--")
        leg_txt = "CAM rỗng" if not cam_leg.any() else f"E_mask={float(cam_leg[mask].sum()/(cam_leg.sum()+1e-8)):.3f}"
        axes[i, 2].set_xlabel(leg_txt, fontsize=8, color="#c53030" if not cam_leg.any() else "#222222")
        axes[i, 2].set_xticks([])
        axes[i, 2].set_yticks([])

        # Col 3: Corrected
        axes[i, 3].imshow(overlay(disp, cam_cor))
        axes[i, 3].contour(mask, levels=[0.5], colors=["#ffffff"], linewidths=0.8, linestyles="--")
        cor_txt = "CAM rỗng" if not cam_cor.any() else f"E_mask={float(cam_cor[mask].sum()/(cam_cor.sum()+1e-8)):.3f}"
        axes[i, 3].set_xlabel(cor_txt, fontsize=8, color="#c53030" if not cam_cor.any() else "#222222")
        axes[i, 3].set_xticks([])
        axes[i, 3].set_yticks([])

    fig.suptitle(f"Đối chiếu Grad-CAM++ Legacy vs Corrected — {model_name}", fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def main() -> None:
    torch.manual_seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    LEG_DIR.mkdir(parents=True, exist_ok=True)
    COR_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    man_full = pd.read_csv(ROOT / "data/processed/master_manifest.csv", keep_default_na=False)
    man = man_full[(man_full.source_dataset == "figshare") & (man_full.split == "test")].set_index("image_id", verify_integrity=True)
    assert len(man) == 455, f"Expected 455 test images, got {len(man)}"

    comparison_rows = []
    leg_quant_json = {}
    cor_quant_json = {}
    fwd_checks = {}
    fig103673_slices_cache = {}  # {model: (disp, mask, cam_leg, cam_cor, pred, conf)}
    target_103673_id = "figshare_256"  # lát giữa đại diện của fig_103673 (area 1.35%)

    for model_name, rd in RUNS.items():
        run_dir = ROOT / rd
        model, cfg, _ = load_run(run_dir, dev)
        df = pd.read_csv(run_dir / "predictions_test.csv")
        df["image_id"] = df["image_id"].astype(str)
        assert df.image_id.is_unique and set(df.image_id) == set(man.index)
        locked = man.loc[df.image_id]
        assert np.array_equal(df.label.to_numpy(), locked.label_id.to_numpy())
        assert np.array_equal(df.pid.to_numpy(), locked.patient_or_cluster_id.to_numpy())
        df["is_correct"] = df.label == df.pred

        cases = _select_visual_cases(df)
        need_cache = set(cases["image_id"].astype(str)) | {target_103673_id}
        cam_cache = {}

        # Chạy riêng lẻ từng cấu hình để đảm bảo không chồng chéo hook
        per_img = {}
        for cfg_name, is_legacy in (("legacy", True), ("corrected", False)):
            assert_clean_hooks(model)
            with GradCAMPlusPlus(model, legacy_targets=is_legacy) as cam_fn:
                assert len(cam_fn.layer._forward_hooks) == 1
                if model_name == "convnext_tiny":
                    assert len(model.backbone.head.norm._forward_hooks) == (0 if is_legacy else 1)

                target_layer_name = cam_fn.target_layer_name
                grad_rule = cam_fn.gradient_rule

                for _, r in df.iterrows():
                    iid = str(r.image_id)
                    row = man.loc[iid]
                    x, disp = prep(cfg, model.norm_mode, str(ROOT / row["image_path"]), dev)
                    cam, c_exp, probs_now = cam_fn(x, int(r.pred))
                    assert c_exp == int(r.pred)
                    logits_now = cam_fn.last_logits.cpu().numpy()[0]
                    pred_now = int(np.argmax(logits_now))
                    mask = read_mask(str(ROOT / row["mask_path"]), cam.shape)
                    has_sig = bool(cam.any())
                    eng = float(cam[mask].sum() / (cam.sum() + 1e-8))
                    hit = bool(has_sig and mask[np.unravel_index(cam.argmax(), cam.shape)])
                    area = float(mask.mean())

                    rec = per_img.setdefault(iid, dict(
                        image_id=iid,
                        pid=str(r.pid),
                        label=int(r.label),
                        pred=int(r.pred),
                        conf=float(r.conf),
                        is_correct=bool(r.is_correct),
                        tumor_area_ratio=area,
                    ))
                    rec[f"{cfg_name}_empty"] = not has_sig
                    rec[f"{cfg_name}_energy"] = eng
                    rec[f"{cfg_name}_hit"] = hit
                    rec[f"{cfg_name}_pred_fwd"] = pred_now
                    rec[f"{cfg_name}_logits"] = logits_now
                    rec[f"{cfg_name}_probs"] = probs_now

                    if iid in need_cache:
                        if iid not in cam_cache:
                            cam_cache[iid] = [disp, mask, None, None]
                        cam_cache[iid][2 if is_legacy else 3] = cam
                        if iid == target_103673_id:
                            if model_name not in fig103673_slices_cache:
                                fig103673_slices_cache[model_name] = [disp, mask, None, None, int(r.pred), float(r.conf)]
                            fig103673_slices_cache[model_name][2 if is_legacy else 3] = cam
            assert_clean_hooks(model)
            if is_legacy:
                leg_meta = (target_layer_name, grad_rule)
            else:
                cor_meta = (target_layer_name, grad_rule)

        # Kiểm tra forward equivalence giữa legacy và corrected trên toàn bộ 455 ảnh
        max_logit_diff = 0.0
        max_prob_diff = 0.0
        pred_flips = 0
        pred_vs_csv_flips_leg = 0
        pred_vs_csv_flips_cor = 0
        rows_clean = []
        for iid, rec in per_img.items():
            l_leg, l_cor = rec.pop("legacy_logits"), rec.pop("corrected_logits")
            p_leg, p_cor = rec.pop("legacy_probs"), rec.pop("corrected_probs")
            max_logit_diff = max(max_logit_diff, float(np.abs(l_leg - l_cor).max()))
            max_prob_diff = max(max_prob_diff, float(np.abs(p_leg - p_cor).max()))
            pred_flips += int(rec["legacy_pred_fwd"] != rec["corrected_pred_fwd"])
            pred_vs_csv_flips_leg += int(rec["legacy_pred_fwd"] != rec["pred"])
            pred_vs_csv_flips_cor += int(rec["corrected_pred_fwd"] != rec["pred"])
            rows_clean.append(rec)

        pdf = pd.DataFrame(rows_clean).sort_values("image_id").reset_index(drop=True)
        pdf[["image_id", "pid", "label", "pred", "conf", "is_correct", "tumor_area_ratio", "legacy_empty", "legacy_hit", "legacy_energy"]].to_csv(
            LEG_DIR / f"per_image_{model_name}.csv", index=False
        )
        pdf[["image_id", "pid", "label", "pred", "conf", "is_correct", "tumor_area_ratio", "corrected_empty", "corrected_hit", "corrected_energy"]].to_csv(
            COR_DIR / f"per_image_{model_name}.csv", index=False
        )

        fwd_checks[model_name] = dict(
            max_logit_abs_diff=max_logit_diff,
            max_prob_abs_diff=max_prob_diff,
            pred_flips_legacy_vs_corrected=pred_flips,
            pred_vs_saved_csv_flips_legacy=pred_vs_csv_flips_leg,
            pred_vs_saved_csv_flips_corrected=pred_vs_csv_flips_cor,
        )

        # Tổng hợp 3 tập con cho từng cấu hình
        all_mask = np.ones(len(pdf), dtype=bool)
        leg_non_empty = ~pdf["legacy_empty"].to_numpy(dtype=bool)
        cor_non_empty = ~pdf["corrected_empty"].to_numpy(dtype=bool)
        shared_non_empty = leg_non_empty & cor_non_empty

        for cfg_name, meta, own_mask in (
            ("legacy", leg_meta, leg_non_empty),
            ("corrected", cor_meta, cor_non_empty),
        ):
            for subset_name, smask in (
                ("all_455", all_mask),
                ("non_empty_own", own_mask),
                ("non_empty_shared", shared_non_empty),
            ):
                m = _subset_metrics(pdf, smask, cfg_name)
                comparison_rows.append(dict(
                    model=model_name,
                    configuration=cfg_name,
                    target_layer=meta[0],
                    gradient_rule=meta[1],
                    subset=subset_name,
                    **m,
                    max_logit_abs_diff_vs_legacy=0.0 if cfg_name == "legacy" else max_logit_diff,
                    pred_flips_vs_legacy=0 if cfg_name == "legacy" else pred_flips,
                ))
                if subset_name == "all_455":
                    target_dict = leg_quant_json if cfg_name == "legacy" else cor_quant_json
                    target_dict[model_name] = dict(
                        target_layer=meta[0],
                        gradient_rule=meta[1],
                        **m,
                    )

        # Vẽ hình đối chiếu cho từng model
        _plot_comparison_grid(model_name, cases, cam_cache, FIG_DIR / f"gradcam_compare_{model_name}.png")
        del model
        torch.cuda.empty_cache()

    # Vẽ hình riêng cho fig_103673 trên cả 3 mô hình
    fig, axes = plt.subplots(3, 4, figsize=(13.5, 9.6), squeeze=False)
    for j, title in enumerate(["MRI gốc", "Ground Truth Mask", "Grad-CAM++ Legacy", "Grad-CAM++ Corrected"]):
        axes[0, j].set_title(title, fontsize=11, fontweight="bold", pad=8)
    for i, mname in enumerate(["resnet50", "convnext_tiny", "swin_tiny"]):
        disp, mask, cam_leg, cam_cor, pred, conf = fig103673_slices_cache[mname]
        axes[i, 0].imshow(disp, cmap="gray")
        axes[i, 0].set_ylabel(f"{mname}\n{target_103673_id}\nPID: fig_103673", fontsize=9, fontweight="bold")
        axes[i, 1].imshow(disp, cmap="gray")
        axes[i, 1].contour(mask, levels=[0.5], colors=["#00ff66"], linewidths=1.3)
        axes[i, 1].set_xlabel(f"GT=meningioma | Pred={CLASS_NAMES[pred]} ({conf:.2f})", fontsize=8.5, color="#c53030")
        axes[i, 2].imshow(overlay(disp, cam_leg))
        axes[i, 2].contour(mask, levels=[0.5], colors=["#ffffff"], linewidths=0.8, linestyles="--")
        axes[i, 2].set_xlabel("CAM rỗng" if not cam_leg.any() else f"E_mask={float(cam_leg[mask].sum()/(cam_leg.sum()+1e-8)):.3f}", fontsize=8.5)
        axes[i, 3].imshow(overlay(disp, cam_cor))
        axes[i, 3].contour(mask, levels=[0.5], colors=["#ffffff"], linewidths=0.8, linestyles="--")
        axes[i, 3].set_xlabel("CAM rỗng" if not cam_cor.any() else f"E_mask={float(cam_cor[mask].sum()/(cam_cor.sum()+1e-8)):.3f}", fontsize=8.5)
        for j in range(4):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
    fig.suptitle(f"Bệnh nhân fig_103673 ({target_103673_id}) — Đối chiếu Grad-CAM++ Legacy vs Corrected trên 3 mô hình", fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(FIG_DIR / "gradcam_compare_fig_103673_3models.png", dpi=150)
    plt.close(fig)

    # Lưu bảng và JSON
    cdf = pd.DataFrame(comparison_rows)
    cdf.to_csv(OUT / "gradcam_comparison.csv", index=False)
    (LEG_DIR / "gradcampp_quant_vs_gt_mask.json").write_text(json.dumps(leg_quant_json, indent=2, ensure_ascii=False), encoding="utf-8")
    (COR_DIR / "gradcampp_quant_vs_gt_mask.json").write_text(json.dumps(cor_quant_json, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT / "gradcam_forward_checks.json").write_text(json.dumps(fwd_checks, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== FORWARD EQUIVALENCE CHECKS ===")
    print(json.dumps(fwd_checks, indent=2))
    print("\n=== COMPARISON SUMMARY (all_455) ===")
    print(cdf[cdf.subset == "all_455"][["model", "configuration", "empty_cam_count", "empty_cam_rate", "pointing_game_acc", "energy_in_mask_mean", "energy_in_mask_correct", "energy_in_mask_wrong"]].to_string(index=False))
    print("\n=== COMPARISON SUMMARY (non_empty_shared) ===")
    print(cdf[cdf.subset == "non_empty_shared"][["model", "configuration", "n", "pointing_game_acc", "energy_in_mask_mean", "energy_in_mask_correct", "energy_in_mask_wrong"]].to_string(index=False))


if __name__ == "__main__":
    main()

"""Giai đoạn 3: độ nhạy theo bệnh nhân, metric cân bằng bệnh nhân, phân loại mức bệnh nhân,
leave-one-patient-out, paired cluster bootstrap. Chỉ đọc prediction CSV đã có (không train/không đổi model)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "outputs/thesis_experiments/02_classification/predictions"
OUT = ROOT / "outputs/thesis_experiments/03_scientific_review"
MODELS = {"resnet50": "ResNet-50", "convnext_tiny": "ConvNeXt-Tiny", "swin_tiny": "Swin-Tiny"}
LABELS = [0, 1, 2]
SEED, B = 20261220, 10000


def mf1(y, p):
    return f1_score(y, p, labels=LABELS, average="macro", zero_division=0)


def load(split):
    d = {}
    for k in MODELS:
        df = pd.read_csv(P / f"{k}_{split}.csv").sort_values("image_id").reset_index(drop=True)
        d[k] = df
    base = d["resnet50"]
    for k, df in d.items():
        assert (df.image_id.values == base.image_id.values).all() and (df.gt_id.values == base.gt_id.values).all(), k
        pc = df[["p_glioma", "p_meningioma", "p_pituitary"]].values
        assert np.allclose(pc.sum(1), 1, atol=1e-4), k
        assert (pc.argmax(1) == df.pred_id.values).all(), f"{k}: argmax != pred"
    return d


def patient_balanced(df):
    """Mỗi PID trọng số 1 (trọng số ảnh = 1/n_slices)."""
    w = 1.0 / df.groupby("patient_id").image_id.transform("size").values
    acc = np.average(df.is_correct.values.astype(float), weights=w)
    f1 = f1_score(df.gt_id, df.pred_id, labels=LABELS, average="macro", sample_weight=w, zero_division=0)
    return acc, f1


def patient_level(df):
    g = df.groupby("patient_id")
    lab = g.gt_id.agg(lambda s: s.iloc[0] if s.nunique() == 1 else -1)
    assert (lab >= 0).all(), "PID có nhiều nhãn"
    prob = g[["p_glioma", "p_meningioma", "p_pituitary"]].mean()
    pred = prob.values.argmax(1)
    return lab.values, pred, prob.index.values


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    te, va = load("test"), load("val")
    summary = {"seed": SEED, "B": B}
    # ---- Overall metrics (image / patient-balanced / patient-level) ----
    rows = []
    for k, df in te.items():
        pb = patient_balanced(df)
        yl, pl, _ = patient_level(df)
        rows.append(dict(model=MODELS[k], img_acc=accuracy_score(df.gt_id, df.pred_id), img_mf1=mf1(df.gt_id, df.pred_id),
                         pb_acc=pb[0], pb_mf1=pb[1], pt_acc=accuracy_score(yl, pl), pt_mf1=mf1(yl, pl),
                         pt_n=len(yl), pt_wrong=int((yl != pl).sum())))
    overall = pd.DataFrame(rows)
    overall.to_csv(OUT / "overall_metric_views.csv", index=False)
    summary["overall"] = overall.round(4).to_dict("records")
    # ---- LOPO ----
    pids = te["resnet50"].patient_id.unique()
    sens = []
    for pid in sorted(pids):
        r = dict(pid_removed=pid, n_slices=int((te["resnet50"].patient_id == pid).sum()),
                 gt_class=te["resnet50"].loc[te["resnet50"].patient_id == pid, "ground_truth"].iloc[0])
        for k, df in te.items():
            sub = df[df.patient_id != pid]
            base_acc, base_f1 = accuracy_score(df.gt_id, df.pred_id), mf1(df.gt_id, df.pred_id)
            a, f = accuracy_score(sub.gt_id, sub.pred_id), mf1(sub.gt_id, sub.pred_id)
            pa, pf = patient_balanced(sub)
            r[f"{k}_errors_in_pid"] = int((~df.loc[df.patient_id == pid, "is_correct"]).sum())
            r[f"{k}_acc"], r[f"{k}_mf1"] = round(a, 4), round(f, 4)
            r[f"{k}_d_acc"], r[f"{k}_d_mf1"] = round(a - base_acc, 4), round(f - base_f1, 4)
            r[f"{k}_pb_mf1"] = round(pf, 4)
        rk = sorted(MODELS, key=lambda k: -r[f"{k}_mf1"])
        r["ranking_by_mf1"] = ">".join(MODELS[k] for k in rk)
        sens.append(r)
    sens = pd.DataFrame(sens).sort_values("convnext_tiny_d_mf1", ascending=False)
    sens.to_csv(OUT / "patient_sensitivity.csv", index=False)
    summary["lopo_ranking_counts"] = sens.ranking_by_mf1.value_counts().to_dict()
    summary["lopo_range_mf1"] = {MODELS[k]: [float(sens[f"{k}_mf1"].min()), float(sens[f"{k}_mf1"].max())] for k in MODELS}
    # ---- Paired cluster bootstrap ----
    rng = np.random.default_rng(SEED)
    base = te["resnet50"]
    pid_idx = {p: np.flatnonzero(base.patient_id.values == p) for p in pids}
    y = base.gt_id.values
    preds = {k: df.pred_id.values for k, df in te.items()}
    draws = {k: {"acc": np.empty(B), "mf1": np.empty(B)} for k in MODELS}
    n_missing = 0
    for b in range(B):
        sel = rng.choice(pids, size=len(pids), replace=True)
        idx = np.concatenate([pid_idx[p] for p in sel])
        yy = y[idx]
        n_missing += int(len(np.unique(yy)) < 3)
        for k in MODELS:
            pp = preds[k][idx]
            draws[k]["acc"][b] = (pp == yy).mean()
            draws[k]["mf1"][b] = mf1(yy, pp)  # lớp vắng: F1 tính trên cả 3 nhãn, zero_division=0 (giữ mẫu)
    pairs = [("convnext_tiny", "resnet50"), ("convnext_tiny", "swin_tiny"), ("resnet50", "swin_tiny")]
    out = []
    for a_, b_ in pairs:
        for met in ("acc", "mf1"):
            fa = accuracy_score if met == "acc" else mf1
            obs = fa(y, preds[a_]) - fa(y, preds[b_])
            d = draws[a_][met] - draws[b_][met]
            lo, hi = np.percentile(d, [2.5, 97.5])
            p2 = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
            out.append(dict(model_a=MODELS[a_], model_b=MODELS[b_], metric="accuracy" if met == "acc" else "macro_f1",
                            observed_diff=round(obs, 4), boot_mean_diff=round(d.mean(), 4), ci95_low=round(lo, 4), ci95_high=round(hi, 4),
                            p_two_sided_boot=round(p2, 4), ci_excludes_0=bool(lo > 0 or hi < 0),
                            n_boot=B, seed=SEED, resample_unit="patient_id (37 PID, with replacement)",
                            draws_with_missing_class=n_missing))
    pd.DataFrame(out).to_csv(OUT / "paired_bootstrap_results.csv", index=False)
    summary["bootstrap"] = out
    # ---- Checkpoint selection consistency (val) ----
    ck = []
    for k, rd in {"resnet50": "resnet50_figshare_split_s42_main_20261206_161346",
                  "convnext_tiny": "convnext_tiny_figshare_split_s42_20261212_204319",
                  "swin_tiny": "swin_tiny_figshare_split_s42_20261212_210040"}.items():
        h = pd.read_csv(ROOT / "outputs/cls" / rd / "history.csv")
        col = [c for c in h.columns if "f1" in c.lower() and "val" in c.lower()][0]
        best = int(h.loc[h[col].idxmax(), "epoch"]) if "epoch" in h else int(h[col].idxmax()) + 1
        vf = mf1(va[k].gt_id, va[k].pred_id)
        n_ties = int((h[col] >= h[col].max() - 0.005).sum())
        ck.append(dict(model=MODELS[k], history_col=col, argmax_epoch=best, max_val_f1_history=round(float(h[col].max()), 4),
                       val_f1_from_pred_csv=round(vf, 4), epochs_within_0_5pt_of_best=n_ties, epochs=len(h),
                       val_errors=int((~va[k].is_correct).sum()), val_n=len(va[k])))
    summary["checkpoint"] = ck
    # ---- 103673 ----
    rows = []
    for k, df in te.items():
        s = df[df.patient_id == "fig_103673"]
        rows.append(dict(model=MODELS[k], n=len(s), wrong=int((~s.is_correct).sum()), pred_counts=s.predicted_label.value_counts().to_dict(),
                         p_men_mean=round(s.p_meningioma.mean(), 4), p_pit_mean=round(s.p_pituitary.mean(), 4),
                         p_gli_mean=round(s.p_glioma.mean(), 4), conf_min=round(s.confidence.min(), 4), conf_max=round(s.confidence.max(), 4)))
    summary["fig_103673"] = rows
    # Đóng góp lỗi của 103673
    summary["errors_total"] = {MODELS[k]: int((~df.is_correct).sum()) for k, df in te.items()}
    (OUT / "stats_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items()}, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()

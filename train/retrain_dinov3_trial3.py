"""Retrain đối chứng DINOv3 ConvNeXt-Tiny Trial 3 trên toàn bộ Figshare Train (2.151) & Official Validation (458).

Nguyên tắc:
- KHÔNG sửa outputs/thesis_experiments/dinov3_hpo/study/best_config.json hay optuna_study.db.
- Trial 0 (D1) giữ nguyên kết luận thắng chính thức theo protocol HPO v1.1.
- Trial 3 được huấn luyện lại độc lập vào outputs/thesis_experiments/dinov3_hpo/trial3_confirmatory/.
- Tuyệt đối KHÔNG mở tập Test.
- Xác minh manifest SHA-256 và protocol lock 4.4.2.1-v1 trước và sau thực nghiệm.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cbir.check_global import check as check_global_run  # noqa: E402
from cbir.check_morphology_modern import check_modern  # noqa: E402
from cbir.evaluate_global import read_config, run as run_global_cbir  # noqa: E402
from cbir.evaluate_morphology_modern import evaluate_modern  # noqa: E402
from cbir.extract import PID, disjoint, splits  # noqa: E402
from cbir.morphology_lock import CFG as LOCKED_MORPH_CFG, verify_lock  # noqa: E402
from models.classifiers import build_classifier  # noqa: E402
from train.dinov3_hpo import _build_loaders_from_dfs, build_dinov3_llrd_optimizer  # noqa: E402
from train.train_cls import build_warmup_cosine_scheduler, run_evaluation  # noqa: E402
from train.utils import accum_window_len, compute_class_weights, get_git_commit, seed_everything  # noqa: E402

MANIFEST_SHA_FILE = Path("data/processed/master_manifest.csv.sha256")
STUDY_DIR = Path("outputs/thesis_experiments/dinov3_hpo/study")
OUT_DIR = Path("outputs/thesis_experiments/dinov3_hpo/trial3_confirmatory")
MODEL_ID = "convnext_tiny_dinov3_trial3"
ENCODER_ORDER = ["convnext_tiny", "convnext_tiny_dinov3_d1", MODEL_ID]
ENCODER_LABELS = {
    "convnext_tiny": "ConvNeXt V1",
    "convnext_tiny_dinov3_d1": "DINOv3 D1 (Trial 0)",
    MODEL_ID: "DINOv3 Trial 3",
}


def verify_manifest_sha256(manifest_path: Path) -> str:
    expected = MANIFEST_SHA_FILE.read_text(encoding="utf-8").strip().split()[0].lower()
    actual = hashlib.sha256(manifest_path.read_bytes()).hexdigest().lower()
    if actual != expected:
        raise RuntimeError(f"Manifest SHA-256 mismatch! expected={expected}, actual={actual}")
    return actual


def load_trial_params_readonly(trial_number: int = 3) -> tuple[dict[str, float], dict]:
    """Đọc siêu tham số chưa làm tròn của Trial từ Optuna DB (read-only) và đối chiếu trials.csv."""
    db_path = STUDY_DIR / "optuna_study.db"
    if not db_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy Optuna DB: {db_path}")
    # Dùng sqlite3 read-only URI trước để chắc chắn không chạm DB, sau đó đọc qua Optuna
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT tp.param_name, tp.param_value
            FROM trial_params tp
            JOIN trials t ON tp.trial_id = t.trial_id
            WHERE t.number = ?
            """,
            (trial_number,),
        )
        db_params = {k: float(v) for k, v in cur.fetchall()}
    finally:
        conn.close()

    required_keys = {"backbone_lr", "head_lr", "weight_decay", "layer_decay"}
    if set(db_params.keys()) != required_keys:
        raise ValueError(f"Thiếu tham số cho Trial {trial_number}: {db_params}")

    # Đối chiếu trials.csv
    df_trials = pd.read_csv(STUDY_DIR / "trials.csv")
    row = df_trials[df_trials["trial"] == trial_number]
    if len(row) != 1:
        raise ValueError(f"Không tìm thấy đúng 1 dòng Trial {trial_number} trong trials.csv")
    r0 = row.iloc[0]
    for k in required_keys:
        if not np.isclose(db_params[k], float(r0[k]), rtol=1e-12, atol=1e-15):
            raise ValueError(f"Sai lệch tham số {k} giữa DB ({db_params[k]}) và trials.csv ({r0[k]})")

    best_cfg = json.loads((STUDY_DIR / "best_config.json").read_text(encoding="utf-8"))
    meta = {
        "trial_number": trial_number,
        "role": "confirmatory_control",
        "official_hpo_winner_unchanged": {
            "best_trial_number": best_cfg["best_trial_number"],
            "is_d1_baseline": best_cfg["is_d1_baseline"],
            "objective": best_cfg["objective"],
            "inner_sem_mAP": best_cfg["d1_baseline"]["inner_sem_mAP"],
            "inner_morph_ndcg10": best_cfg["d1_baseline"]["inner_morph_ndcg10"],
        },
        "trial_inner_metrics": {
            "objective": float(r0["objective"]),
            "inner_val_macro_f1": float(r0["inner_val_macro_f1"]),
            "inner_sem_mAP": float(r0["inner_sem_mAP"]),
            "inner_morph_ndcg10": float(r0["inner_morph_ndcg10"]),
            "best_epoch": int(r0["best_epoch"]),
        },
        "params_exact_unrounded": db_params,
    }
    return db_params, meta


def audit_optuna_pruning() -> dict:
    """Kiểm toán Optuna intermediate values cho toàn bộ 10 trials từ DB (read-only)."""
    db_path = STUDY_DIR / "optuna_study.db"
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT t.trial_id, t.number, t.state
            FROM trials t
            ORDER BY t.number ASC
            """
        )
        trials_raw = cur.fetchall()
        rows = []
        for tid, number, state in trials_raw:
            cur.execute(
                """
                SELECT step, intermediate_value
                FROM trial_intermediate_values
                WHERE trial_id = ?
                ORDER BY step ASC
                """,
                (tid,),
            )
            ivals = {int(s): float(v) for s, v in cur.fetchall()}
            cur.execute("SELECT value FROM trial_values WHERE trial_id = ?", (tid,))
            val_row = cur.fetchone()
            val = float(val_row[0]) if (val_row and val_row[0] is not None) else None
            rows.append(
                {
                    "trial": int(number),
                    "state": str(state),
                    "final_value": val,
                    "n_intermediate_values": len(ivals),
                    "steps_reported": sorted(ivals.keys()),
                    "step6_value": ivals.get(6),
                    "last_step": max(ivals.keys()) if ivals else None,
                    "last_intermediate_value": ivals[max(ivals.keys())] if ivals else None,
                    "intermediate_values": ivals,
                }
            )
    finally:
        conn.close()

    trials_0_2_reported = any(r["n_intermediate_values"] > 0 for r in rows if r["trial"] in (0, 1, 2))
    completed_with_ivals = [r["trial"] for r in rows if r["state"] == "COMPLETE" and r["n_intermediate_values"] > 0]
    pruned_at_6 = [r["trial"] for r in rows if r["state"] == "PRUNED" and r["last_step"] == 6]
    t3_step6 = next((r["step6_value"] for r in rows if r["trial"] == 3), None)

    return {
        "trials": rows,
        "trials_0_2_reported_intermediate_values": trials_0_2_reported,
        "completed_trials_with_intermediate_values": completed_with_ivals,
        "median_pruner_reference_trials": completed_with_ivals,
        "trial3_step6_best_inner_f1": t3_step6,
        "trials_pruned_at_step6": pruned_at_6,
        "root_cause": (
            "Trong train/dinov3_hpo.py dòng 375, lệnh `trial.report(best_f1, step=epoch)` bị đặt bên trong "
            "điều kiện `if trial.number >= n_startup_trials` (n_startup_trials=3). Do đó Trial 0, 1, 2 "
            "KHÔNG báo cáo bất kỳ intermediate value nào. Khi Trial 3 hoàn thành với best_inner_f1 ở epoch 6 = "
            f"{t3_step6:.4f}, Trial 3 trở thành trial COMPLETE duy nhất có lịch sử intermediate values, "
            "biến giá trị epoch 6 của Trial 3 thành ngưỡng median duy nhất của MedianPruner. Mọi Trial 4–9 "
            "có best_inner_f1 tại epoch 6 thấp hơn Trial 3 đều bị prune ngay ở epoch 6."
        ),
        "proxy_limitation": (
            "Dùng inner_val Macro-F1 làm pruning proxy cho mục tiêu Morphological Retrieval nDCG@10 có độ lệch "
            "mục tiêu (objective-proxy mismatch): một cấu hình có thể đạt Macro-F1 thấp hơn một chút ở epoch 6 "
            "(ví dụ do backbone_lr thấp hơn hoặc layer_decay mạnh hơn, hội tụ chậm hơn ở giai đoạn đầu) nhưng "
            "lại giữ cấu trúc không gian đặc trưng hình thái tốt hơn ở các epoch sau. Hơn nữa, việc báo cáo "
            "`best_f1` tích lũy thay vì giá trị theo epoch và thiếu báo cáo ở startup trials làm khuếch đại "
            "nguy cơ loại sớm các ứng viên tiềm năng."
        ),
    }


def paired_cluster_bootstrap(
    df: pd.DataFrame,
    metric_col: str,
    models: list[str],
    pid_col: str = PID,
    n_boot: int = 10000,
    seed: int = 20261220,
) -> pd.DataFrame:
    """Paired cluster bootstrap theo PID (resample PID có hoàn lại, B=10.000)."""
    rng = np.random.default_rng(seed)
    piv = df.pivot(index="query_id", columns="model", values=metric_col)
    meta = df.drop_duplicates("query_id").set_index("query_id")[pid_col]
    pids = np.sort(meta.unique())
    pid_to_idx = {p: np.flatnonzero(meta.reindex(piv.index).to_numpy() == p) for p in pids}
    idx_list = [pid_to_idx[p] for p in pids]
    mat = {m: piv[m].to_numpy(dtype=np.float64) for m in models}

    # Pre-sample cluster draws
    n_pids = len(pids)
    draws = rng.integers(0, n_pids, size=(n_boot, n_pids))
    # Compute per-PID sums and counts for fast vectorized cluster bootstrap!
    pid_counts = np.array([len(ix) for ix in idx_list], dtype=np.float64)
    pid_sums = {m: np.array([mat[m][ix].sum() for ix in idx_list], dtype=np.float64) for m in models}

    boot_means = {}
    denom = pid_counts[draws].sum(axis=1)
    for m in models:
        boot_means[m] = pid_sums[m][draws].sum(axis=1) / denom

    out_rows = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            a, b = models[i], models[j]
            obs_a = float(mat[a].mean())
            obs_b = float(mat[b].mean())
            diff_obs = obs_b - obs_a
            diff_boot = boot_means[b] - boot_means[a]
            ci_lo, ci_hi = np.quantile(diff_boot, [0.025, 0.975])
            p_two = float(2.0 * min(np.mean(diff_boot <= 0.0), np.mean(diff_boot >= 0.0)))
            out_rows.append(
                {
                    "metric": metric_col,
                    "model_a": a,
                    "model_b": b,
                    "mean_a": round(obs_a, 6),
                    "mean_b": round(obs_b, 6),
                    "diff_b_minus_a": round(diff_obs, 6),
                    "ci95_low": round(float(ci_lo), 6),
                    "ci95_high": round(float(ci_hi), 6),
                    "excludes_zero": bool((ci_lo > 0.0) or (ci_hi < 0.0)),
                    "p_two_sided_boot": round(min(1.0, p_two), 5),
                    "n_pids": n_pids,
                    "n_boot": n_boot,
                }
            )
    return pd.DataFrame(out_rows)


def count_params(model_name: str, cfg: dict) -> tuple[int, int]:
    m = build_classifier(model_name, num_classes=3, cfg=cfg, pretrained=False)
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    del m
    return total, trainable


def make_plots(
    history_df: pd.DataFrame,
    comp_df: pd.DataFrame,
    boot_df: pd.DataFrame,
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Training curve
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="Train Loss", color="#2b6cb0")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="Val Loss", color="#dd6b20")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("DINOv3 Trial 3 — Loss Curve", fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.35)

    best_idx = int(history_df["val_macro_f1"].idxmax())
    best_ep = int(history_df.loc[best_idx, "epoch"])
    best_f1 = float(history_df.loc[best_idx, "val_macro_f1"])
    axes[1].plot(history_df["epoch"], history_df["val_macro_f1"] * 100, label="Val Macro-F1 (%)", color="#2f855a")
    axes[1].plot(history_df["epoch"], history_df["val_acc"] * 100, "--", label="Val Accuracy (%)", color="#4a5568")
    axes[1].axvline(best_ep, color="#e53e3e", linestyle=":", label=f"Best Ep {best_ep} ({best_f1*100:.2f}%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score (%)")
    axes[1].set_title("DINOv3 Trial 3 — Official Validation", fontweight="bold")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"trial3_training_curve.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Pareto frontier: Semantic mAP vs Morphological nDCG@10
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    colors = {"convnext_tiny": "#4a5568", "convnext_tiny_dinov3_d1": "#2b6cb0", MODEL_ID: "#2f855a"}
    markers = {"convnext_tiny": "s", "convnext_tiny_dinov3_d1": "o", MODEL_ID: "D"}
    for r in comp_df.itertuples():
        lbl = ENCODER_LABELS.get(r.model, r.model)
        if r.pareto_optimal:
            lbl += " [Pareto]"
        ax.scatter(
            r.sem_mAP,
            r.morph_ndcg10,
            s=130,
            color=colors.get(r.model, "#2b6cb0"),
            marker=markers.get(r.model, "o"),
            edgecolors="black",
            linewidth=1.1,
            zorder=4,
            label=lbl,
        )
        ax.annotate(
            ENCODER_LABELS.get(r.model, r.model),
            (r.sem_mAP, r.morph_ndcg10),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=9,
            fontweight="bold",
        )
    pareto_pts = comp_df[comp_df["pareto_optimal"]].sort_values("sem_mAP")
    if len(pareto_pts) >= 2:
        ax.plot(pareto_pts["sem_mAP"], pareto_pts["morph_ndcg10"], "--", color="#c53030", linewidth=1.6, label="Pareto Frontier")
    ax.set_xlabel("Semantic Retrieval mAP (Official Validation)")
    ax.set_ylabel("Morphological Retrieval nDCG@10 (4.4.2.1-v1)")
    ax.set_title("Pareto Frontier: Semantic vs. Morphological Retrieval", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.5, loc="lower left")
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"pareto_semantic_vs_morphology.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. 3-Encoder comparison + Paired Bootstrap 95% CI
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    x = np.arange(len(comp_df))
    w = 0.25
    labels = [ENCODER_LABELS.get(m, m) for m in comp_df["model"]]
    axes[0].bar(x - w, comp_df["val_macro_f1"], width=w, label="Val Macro-F1", color="#805ad5")
    axes[0].bar(x, comp_df["sem_mAP"], width=w, label="Semantic mAP", color="#2b6cb0")
    axes[0].bar(x + w, comp_df["morph_ndcg10"], width=w, label="Morph nDCG@10", color="#2f855a")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=9)
    axes[0].set_ylim(0.5, 1.03)
    axes[0].set_ylabel("Score")
    axes[0].set_title("3-Encoder Official Validation Comparison", fontweight="bold")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Bootstrap CI forest plot
    bsub = boot_df.copy()
    ylabels = [
        f"{'Sem mAP' if r.metric == 'AP' else 'Morph nDCG@10'}\n{ENCODER_LABELS[r.model_b]} − {ENCODER_LABELS[r.model_a]}"
        for r in bsub.itertuples()
    ]
    y_pos = np.arange(len(bsub))
    diffs = bsub["diff_b_minus_a"].to_numpy()
    err_lo = diffs - bsub["ci95_low"].to_numpy()
    err_hi = bsub["ci95_high"].to_numpy() - diffs
    axes[1].errorbar(diffs, y_pos, xerr=[err_lo, err_hi], fmt="o", color="#2b6cb0", ecolor="#4a5568", capsize=4)
    axes[1].axvline(0.0, color="#e53e3e", linestyle="--", linewidth=1.2)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(ylabels, fontsize=8)
    axes[1].set_xlabel("Paired Difference (95% PID-Cluster Bootstrap CI)")
    axes[1].set_title("Paired Cluster Bootstrap (34 PIDs, B=10,000)", fontweight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"encoder_comparison_3way.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_vi_report(
    out_dir: Path,
    params_meta: dict,
    train_summary: dict,
    comp_df: pd.DataFrame,
    boot_df: pd.DataFrame,
    audit_info: dict,
    manifest_sha: str,
    lock_version: str,
) -> None:
    lines = [
        "# Báo cáo Thực nghiệm Đối chứng: Retrain DINOv3 Trial 3 & Kiểm toán HPO",
        "",
        "## 1. Mục tiêu & Giữ nguyên Kết luận HPO Chính thức",
        "",
        "- **Kết luận HPO chính thức v1.1 KHÔNG THAY ĐỔI:** Trial 0 (`D1` baseline) vẫn là cấu hình thắng theo protocol HPO v1.1 (`objective = 0.566929`, `inner_sem_mAP = 0.982743`, `inner_morph_ndcg10 = 0.566929`). Tệp `outputs/thesis_experiments/dinov3_hpo/study/best_config.json` và `optuna_study.db` được giữ nguyên hoàn toàn.",
        "- **Mục đích đối chứng:** Trial 3 đạt `inner_morph_ndcg10 = 0.566792` (gần như tương đương D1, kém `0.000137`) nhưng có `inner_sem_mAP = 0.992986` (+0.0102) và `inner_val_macro_f1 = 0.9902` (+0.0146). Thực nghiệm này retrain độc lập Trial 3 trên toàn bộ Figshare Train (`2.151` ảnh / `162` PID) và đánh giá trên Official Validation (`458` ảnh / `34` PID). Tập **Test hoàn toàn đóng**.",
        f"- **Tính toàn vẹn:** `master_manifest.csv` SHA-256 = `{manifest_sha}` (khớp 100%); Morphology Protocol Lock = `{lock_version}` (**PASS**).",
        "",
        "## 2. Siêu tham số Trial 3 (Chưa làm tròn từ Optuna DB) & Quá trình Huấn luyện",
        "",
        "| Siêu tham số | Giá trị chính xác |",
        "| :--- | :--- |",
    ]
    for k, v in params_meta["params_exact_unrounded"].items():
        lines.append(f"| `{k}` | `{v}` |")
    lines += [
        "",
        f"- **Huấn luyện:** Seed `42`, AdamW + LLRD, Effective BS `32` (`16 × 2`), AMP FP16, Warmup `5` epochs, Max `50` epochs, Early Stopping patience `10` theo Official Validation Macro-F1.",
        f"- **Kết quả huấn luyện Trial 3:** Best epoch = **{train_summary['best_epoch']}** / {train_summary['epochs_ran']} epochs | Val Accuracy = **{train_summary['val_metrics']['accuracy']*100:.2f}%** | Val Macro-F1 = **{train_summary['val_metrics']['macro_f1']*100:.2f}%** | Val ECE = **{train_summary['val_metrics']['ece']:.4f}** | Peak VRAM = **{train_summary['peak_vram_gb']:.3f} GB** | Thời gian = **{train_summary['train_time_sec']:.1f} s**.",
        "",
        "## 3. So sánh 3 Encoder trên Official Validation (458 ảnh / 34 PID)",
        "",
        "| Mô hình | Val Acc | Val Macro-F1 | Sem P@1 | Sem P@5 | Sem P@10 | Sem mAP | Sem Macro-mAP | Morph nDCG@5 | Morph nDCG@10 | Morph PD nDCG@10 | Morph Dist@5 | Morph Dist@10 | Latency (ms) | VRAM (MiB) | Params (M) | Pareto |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in comp_df.itertuples():
        lines.append(
            f"| **{ENCODER_LABELS.get(r.model, r.model)}** | {r.val_acc:.4f} | {r.val_macro_f1:.4f} | "
            f"{r.sem_P1:.4f} | {r.sem_P5:.4f} | {r.sem_P10:.4f} | {r.sem_mAP:.4f} | {r.sem_Macro_mAP:.4f} | "
            f"{r.morph_ndcg5:.4f} | {r.morph_ndcg10:.4f} | {r.morph_PD_ndcg10:.4f} | "
            f"{r.morph_dist5:.4f} | {r.morph_dist10:.4f} | {r.latency_median_ms:.2f} | {r.peak_vram_MiB:.1f} | "
            f"{r.params_total_M:.2f} | {'**YES**' if r.pareto_optimal else 'NO'} |"
        )

    lines += [
        "",
        "## 4. Paired Cluster Bootstrap 95% CI theo PID (34 PID, B = 10.000, seed = 20261220)",
        "",
        "| Chỉ số | So sánh (B − A) | Mean A | Mean B | Chênh lệch (B − A) | CI 95% | Loại trừ 0? |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in boot_df.itertuples():
        mname = "Semantic mAP" if r.metric == "AP" else "Morphology nDCG@10"
        lines.append(
            f"| {mname} | {ENCODER_LABELS[r.model_b]} − {ENCODER_LABELS[r.model_a]} | "
            f"{r.mean_a:.4f} | {r.mean_b:.4f} | {r.diff_b_minus_a:+.4f} | "
            f"[{r.ci95_low:+.4f}, {r.ci95_high:+.4f}] | {'**Có**' if r.excludes_zero else 'Không'} |"
        )

    lines += [
        "",
        "## 5. Kiểm toán HPO Optuna Intermediate Values (Lý do Trial 4–9 bị Prune ở Epoch 6)",
        "",
        f"- **Trial 0–2 có báo cáo intermediate values không?** **{'CÓ' if audit_info['trials_0_2_reported_intermediate_values'] else 'KHÔNG'}** (`n_intermediate_values = 0` cho cả 3 trial đầu).",
        f"- **Các trial được MedianPruner sử dụng làm tham chiếu:** `{audit_info['median_pruner_reference_trials']}` (chỉ duy nhất Trial 3, với `best_inner_f1` tại epoch 6 = `{audit_info['trial3_step6_best_inner_f1']:.4f}`).",
        f"- **Các trial bị prune ở epoch 6:** `{audit_info['trials_pruned_at_step6']}`.",
        f"- **Nguyên nhân kỹ thuật:** {audit_info['root_cause']}",
        f"- **Hạn chế của pruning proxy:** {audit_info['proxy_limitation']}",
        "- **Đề xuất cho nghiên cứu tương lai (không chạy lại Optuna đêm nay):**",
        "  1. Luôn gọi `trial.report(...)` cho mọi trial kể cả startup trials (`0..2`), chỉ để `MedianPruner(n_startup_trials=3)` tự quyết định không prune 3 trial đầu.",
        "  2. Thay vì dùng đơn thuần `inner_val Macro-F1` tại epoch 6 làm proxy, cân nhắc đánh giá trực tiếp `inner_morph_ndcg10` định kỳ (ví dụ tại epoch 10, 15, 20) hoặc tăng `n_warmup_steps` lên 10–12 epochs để các cấu hình `backbone_lr` thấp có đủ thời gian hội tụ.",
        "",
        "| Trial | Trạng thái | Số intermediate values | Step báo cáo cuối | Giá trị tại Epoch 6 | Objective cuối |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in audit_info["trials"]:
        s6 = f"{r['step6_value']:.4f}" if r["step6_value"] is not None else "N/A"
        fv = f"{r['final_value']:.6f}" if r["final_value"] is not None else "N/A"
        ls = str(r["last_step"]) if r["last_step"] is not None else "N/A"
        lines.append(f"| {r['trial']} | {r['state']} | {r['n_intermediate_values']} | {ls} | {s6} | {fv} |")

    (out_dir / "trial3_confirmatory_report_vi.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--hpo-config", default="configs/dinov3_hpo.yaml")
    ap.add_argument("--skip-train", action="store_true", help="Chỉ chạy lại bước đánh giá nếu checkpoint đã tồn tại")
    args = ap.parse_args()

    cfg = read_config(args.config)
    hpo_cfg = read_config(args.hpo_config)

    # 1. Xác minh toàn vẹn trước thực nghiệm
    manifest_path = Path(cfg["paths"]["manifest"])
    manifest_sha_before = verify_manifest_sha256(manifest_path)
    lock_before = verify_lock(read_config(LOCKED_MORPH_CFG))
    print(f"[INTEGRITY BEFORE] Manifest SHA-256 OK ({manifest_sha_before[:12]}...) | Lock OK ({lock_before['version']})", flush=True)

    # 2. Đọc tham số chính xác của Trial 3 (read-only) & kiểm toán HPO
    params, params_meta = load_trial_params_readonly(trial_number=3)
    audit_info = audit_optuna_pruning()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "trial3_params_snapshot.json").write_text(json.dumps(params_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (OUT_DIR / "hpo_pruning_audit.json").write_text(json.dumps(audit_info, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(
        [{k: v for k, v in r.items() if k != "intermediate_values"} for r in audit_info["trials"]]
    ).to_csv(OUT_DIR / "hpo_pruning_audit.csv", index=False)
    print(f"[TRIAL 3 PARAMS] {params}", flush=True)

    # 3. Nạp Figshare Train (2.151) và Official Validation (458) — KHÔNG nạp Test
    g_df, q_df = splits(cfg["paths"]["manifest"], "val")
    g_df["label_id"] = g_df["label_id"].astype(int)
    q_df["label_id"] = q_df["label_id"].astype(int)
    disjoint(g_df, q_df)
    assert len(g_df) == 2151 and g_df[PID].nunique() == 162
    assert len(q_df) == 458 and q_df[PID].nunique() == 34

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = OUT_DIR / "retrain_cls"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "best_model.pt"

    if not (args.skip_train and ckpt_path.is_file()):
        seed = int(hpo_cfg["experiment"]["seed"])
        seed_everything(seed)
        class_names = cfg["labels"]["class_names_3"]
        tcfg = hpo_cfg["training"]
        micro_bs = int(tcfg["micro_batch"])
        accum_steps = int(tcfg["accum_steps"])
        assert micro_bs * accum_steps == 32
        epochs = int(tcfg["epochs"])
        warmup = int(tcfg["warmup_epochs"])
        patience = int(tcfg["early_stopping_patience"])

        (run_dir / "config_snapshot.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        tr_loader, va_loader, _ = _build_loaders_from_dfs(cfg, g_df, q_df, micro_bs, seed, int(tcfg["num_workers"]))
        model = build_classifier("convnext_tiny_dinov3", num_classes=3, cfg=cfg, pretrained=True).to(device)
        optimizer = build_dinov3_llrd_optimizer(
            model,
            backbone_lr=params["backbone_lr"],
            head_lr=params["head_lr"],
            weight_decay=params["weight_decay"],
            layer_decay=params["layer_decay"],
        )
        scheduler = build_warmup_cosine_scheduler(optimizer, total_epochs=epochs, warmup_epochs=warmup)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        class_weights = compute_class_weights(g_df["label_id"].tolist(), num_classes=3, device=device)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=float(tcfg["label_smoothing"]))
        eval_criterion = nn.CrossEntropyLoss()

        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        best_f1 = -1.0
        best_epoch = 0
        no_improve = 0
        history = []
        t0 = time.perf_counter()

        for epoch in range(1, epochs + 1):
            ep_t0 = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            run_loss, n_seen = 0.0, 0
            for step_idx, batch in enumerate(tr_loader, start=1):
                x = batch["image"].to(device, non_blocking=True)
                y = batch["label"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    raw_loss = criterion(model(x), y)
                    loss = raw_loss / accum_window_len(step_idx, len(tr_loader), accum_steps)
                scaler.scale(loss).backward()
                run_loss += float(raw_loss.item()) * y.size(0)
                n_seen += y.size(0)
                if step_idx % accum_steps == 0 or step_idx == len(tr_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(tcfg["grad_clip_norm"]))
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            val_m = run_evaluation(model, va_loader, eval_criterion, device, class_names)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(run_loss / max(n_seen, 1), 4),
                    "val_loss": val_m["loss"],
                    "val_acc": val_m["accuracy"],
                    "val_macro_f1": val_m["macro_f1"],
                    "val_ece": val_m["ece"],
                    "epoch_sec": round(time.perf_counter() - ep_t0, 2),
                }
            )
            improved = val_m["macro_f1"] > best_f1
            if improved:
                best_f1 = val_m["macro_f1"]
                best_epoch = epoch
                no_improve = 0
                torch.save(
                    {
                        "model_name": "convnext_tiny_dinov3",
                        "num_classes": 3,
                        "class_names": class_names,
                        "epoch": epoch,
                        "val_macro_f1": best_f1,
                        "trial_number": 3,
                        "hpo_params": params,
                        "state_dict": model.state_dict(),
                    },
                    ckpt_path,
                )
            else:
                no_improve += 1
            print(
                f"  [Trial3 Retrain] Ep {epoch:02d}/{epochs:02d} | tr_loss={history[-1]['train_loss']:.4f} | "
                f"val_acc={val_m['accuracy']*100:5.2f}% | val_F1={val_m['macro_f1']*100:5.2f}% | "
                f"ECE={val_m['ece']:.4f} | {history[-1]['epoch_sec']:.1f}s{' *' if improved else ''}",
                flush=True,
            )
            if no_improve >= patience:
                break

        peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
        history_df = pd.DataFrame(history)
        history_df.to_csv(run_dir / "history.csv", index=False)

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        best_val = run_evaluation(model, va_loader, eval_criterion, device, class_names)
        train_summary = {
            "model_name": MODEL_ID,
            "base_model_name": "convnext_tiny_dinov3",
            "hpo_trial_number": 3,
            "role": "confirmatory_control",
            "hpo_params": params,
            "seed": seed,
            "best_epoch": best_epoch,
            "epochs_ran": len(history),
            "peak_vram_gb": peak_vram_gb,
            "train_time_sec": round(time.perf_counter() - t0, 2),
            "val_metrics": {k: v for k, v in best_val.items() if not k.startswith("_")},
            "test_metrics": None,
            "git_commit": get_git_commit(),
        }
        (run_dir / "summary.json").write_text(json.dumps(train_summary, indent=2, ensure_ascii=False), encoding="utf-8")
        del model, optimizer, scaler, tr_loader, va_loader
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        history_df = pd.read_csv(run_dir / "history.csv")
        train_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))

    # 4. Global Retrieval Validation cho Trial 3
    rc = read_config("configs/retrieval_modern.yaml")
    rc["checkpoints"][MODEL_ID] = ckpt_path.as_posix()
    global_val = OUT_DIR / "global_retrieval" / "val"
    run_global_cbir(MODEL_ID, global_val / MODEL_ID, g_df, q_df, cfg, rc, device)
    pd.read_csv(global_val / MODEL_ID / "summary.csv").to_csv(global_val / "summary.csv", index=False)
    check_global_run(global_val, [MODEL_ID])

    # 5. Morphological Retrieval Validation (4.4.3-modern-v1 trên nền protocol khóa 4.4.2.1-v1)
    morph_cfg = read_config("configs/morphology_modern.yaml")
    for field in ("seed", "random_repeats", "bootstrap_repeats"):
        assert morph_cfg[field] == lock_before[field]
    enc_dirs = {
        "convnext_tiny": "outputs/thesis_experiments/04_global_retrieval/val/convnext_tiny",
        "convnext_tiny_dinov3_d1": "outputs/dinov3_ablation/global/val/convnext_tiny_dinov3_d1",
        MODEL_ID: (global_val / MODEL_ID).as_posix(),
    }
    morph_cfg["encoders"] = enc_dirs
    morph_cfg["output"] = (OUT_DIR / "morphology").as_posix()
    (OUT_DIR / "morphology_trial3.yaml").write_text(yaml.safe_dump(morph_cfg), encoding="utf-8")
    morph_out = Path(morph_cfg["output"]) / morph_cfg["version"] / "validation"
    evaluate_modern(morph_cfg, ENCODER_ORDER, smoke=False, out=morph_out)
    check_modern(morph_out, morph_cfg)

    # 6. Tổng hợp 3 encoder + Paired Cluster Bootstrap (Semantic mAP & Morphology nDCG@10)
    ablation_val = pd.read_csv("outputs/dinov3_ablation/validation.csv").set_index("model")
    msum = pd.read_csv(morph_out / "summary.csv").query("variant == 'main' and gain == 'continuous'")
    m_img = msum[msum["mode"] == "image"].set_index("model")
    m_pd = msum[msum["mode"] == "patient_diverse"].set_index("model")

    param_map = {
        "convnext_tiny": count_params("convnext_tiny", cfg),
        "convnext_tiny_dinov3_d1": count_params("convnext_tiny_dinov3", cfg),
        MODEL_ID: count_params("convnext_tiny_dinov3", cfg),
    }

    comp_rows = []
    sem_pq_parts = []
    for name in ENCODER_ORDER:
        folder = Path(enc_dirs[name])
        s = pd.read_csv(folder / "summary.csv").set_index("mode")
        pq = pd.read_csv(folder / "image_metrics.csv")
        pq["model"] = name
        sem_pq_parts.append(pq[["query_id", PID, "model", "AP"]])

        if name == MODEL_ID:
            val_acc = float(train_summary["val_metrics"]["accuracy"])
            val_f1 = float(train_summary["val_metrics"]["macro_f1"])
            val_ece = float(train_summary["val_metrics"]["ece"])
            best_ep = int(train_summary["best_epoch"])
        else:
            val_acc = float(ablation_val.loc[name, "accuracy"])
            val_f1 = float(ablation_val.loc[name, "macro_f1"])
            val_ece = float(ablation_val.loc[name, "ece"])
            best_ep = int(ablation_val.loc[name, "epoch"])

        p_tot, p_tr = param_map[name]
        comp_rows.append(
            {
                "model": name,
                "best_epoch": best_ep,
                "val_acc": round(val_acc, 4),
                "val_macro_f1": round(val_f1, 4),
                "val_ece": round(val_ece, 4),
                "sem_P1": round(float(s.loc["image", "P@1"]), 4),
                "sem_P5": round(float(s.loc["image", "P@5"]), 4),
                "sem_P10": round(float(s.loc["image", "P@10"]), 4),
                "sem_mAP": round(float(s.loc["image", "mAP"]), 4),
                "sem_Macro_mAP": round(float(s.loc["image", "macro_mAP"]), 4),
                "sem_PD_mAP": round(float(s.loc["patient_diverse", "mAP"]), 4),
                "morph_ndcg5": round(float(m_img.loc[name, "ndcg5"]), 4),
                "morph_ndcg10": round(float(m_img.loc[name, "ndcg10"]), 4),
                "morph_macro_ndcg10": round(float(m_img.loc[name, "macro_ndcg10"]), 4),
                "morph_PD_ndcg10": round(float(m_pd.loc[name, "ndcg10"]), 4),
                "morph_dist5": round(float(m_img.loc[name, "distance5"]), 4),
                "morph_dist10": round(float(m_img.loc[name, "distance10"]), 4),
                "morph_delta_random": round(float(m_img.loc[name, "delta_random"]), 4),
                "latency_median_ms": round(float(s.loc["image", "total_median_ms"]), 2),
                "peak_vram_MiB": round(float(s.loc["image", "peak_vram_MiB"]), 2),
                "params_total_M": round(p_tot / 1e6, 3),
                "params_trainable_M": round(p_tr / 1e6, 3),
            }
        )

    comp_df = pd.DataFrame(comp_rows)
    comp_df["pareto_optimal"] = [
        not (
            (comp_df["sem_mAP"] >= r.sem_mAP)
            & (comp_df["morph_ndcg10"] >= r.morph_ndcg10)
            & ((comp_df["sem_mAP"] > r.sem_mAP) | (comp_df["morph_ndcg10"] > r.morph_ndcg10))
        ).any()
        for r in comp_df.itertuples()
    ]
    comp_df.to_csv(OUT_DIR / "comparison_3encoders.csv", index=False)
    (OUT_DIR / "comparison_3encoders.json").write_text(
        json.dumps(comp_df.to_dict("records"), indent=2, ensure_ascii=False), encoding="utf-8"
    )

    sem_pq_df = pd.concat(sem_pq_parts, ignore_index=True)
    morph_pq_df = pd.read_csv(morph_out / "per_query.csv")
    morph_main = morph_pq_df.query("variant == 'main' and gain == 'continuous' and mode == 'image' and model in @ENCODER_ORDER")

    boot_sem = paired_cluster_bootstrap(sem_pq_df, "AP", ENCODER_ORDER, seed=20261220, n_boot=10000)
    boot_morph = paired_cluster_bootstrap(morph_main, "ndcg10", ENCODER_ORDER, seed=20261220, n_boot=10000)
    boot_df = pd.concat([boot_sem, boot_morph], ignore_index=True)
    boot_df.to_csv(OUT_DIR / "paired_bootstrap_3encoders.csv", index=False)

    # 7. Xuất biểu đồ & báo cáo tiếng Việt
    make_plots(history_df, comp_df, boot_df, OUT_DIR / "figures")
    manifest_sha_after = verify_manifest_sha256(manifest_path)
    lock_after = verify_lock(read_config(LOCKED_MORPH_CFG))
    assert manifest_sha_before == manifest_sha_after
    assert lock_before == lock_after

    write_vi_report(
        OUT_DIR,
        params_meta,
        train_summary,
        comp_df,
        boot_df,
        audit_info,
        manifest_sha_after,
        lock_after["version"],
    )

    print("\n=== HOÀN TẤT THỰC NGHIỆM ĐỐI CHỨNG DINOV3 TRIAL 3 ===", flush=True)
    print(comp_df.to_string(index=False), flush=True)
    print("\n=== PAIRED CLUSTER BOOTSTRAP (34 PID, B=10,000) ===", flush=True)
    print(boot_df.to_string(index=False), flush=True)
    print(f"\n[INTEGRITY AFTER] Manifest SHA-256 OK | Lock {lock_after['version']} OK | Global & Morphology Checker PASS", flush=True)


if __name__ == "__main__":
    main()

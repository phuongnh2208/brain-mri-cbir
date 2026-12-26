"""Optuna TPE Hyperparameter Optimization (LLRD) cho DINOv3 ConvNeXt-Tiny.

Chế độ:
  --mode smoke   : Chạy thử 2 trials x 2 epochs trên tập con nội bộ (kiểm tra toàn bộ luồng).
  --mode run     : Chạy tối đa 10 trials TPE (Trial 0 = D1 baseline) trên inner_train / inner_val.
  --mode retrain : Huấn luyện lại cấu hình tốt nhất trên toàn bộ 2.151 Train và đánh giá Validation chính.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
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
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cbir.check_global import check as check_global_run  # noqa: E402
from cbir.check_morphology_modern import check_modern  # noqa: E402
from cbir.evaluate_global import read_config, run as run_global_cbir  # noqa: E402
from cbir.evaluate_morphology import features as extract_morph_features  # noqa: E402
from cbir.evaluate_morphology_modern import evaluate_modern  # noqa: E402
from cbir.extract import LABEL, PID, disjoint, normalize, splits  # noqa: E402
from cbir.faiss_index import build as build_faiss, search as search_faiss, verify as verify_faiss  # noqa: E402
from cbir.metrics_cbir import aggregate as aggregate_cbir, evaluate as evaluate_cbir  # noqa: E402
from cbir.morphology_lock import CFG as LOCKED_MORPH_CFG, verify_lock  # noqa: E402
from cbir.morphology_metrics import first_per_pid, ideal_gains, metrics as morph_metrics  # noqa: E402
from cbir.morphology_relevance import fit as fit_morph, gains as morph_gains, transform as transform_morph  # noqa: E402
from data.dataset import BrainMRIDataset, _seed_worker, get_transforms  # noqa: E402
from models.classifiers import build_classifier  # noqa: E402
from train.train_cls import build_warmup_cosine_scheduler, run_evaluation  # noqa: E402
from train.utils import accum_window_len, compute_class_weights, get_git_commit, seed_everything  # noqa: E402

DEFAULT_HPO_CFG = Path("configs/dinov3_hpo_v2.yaml")
# v1.1 da dong bang (pruner loi: report sau dieu kien startup). Khong duoc chay lai/ghi de.
LEGACY_STUDY_NAMES = {"dinov3_convnext_tiny_tpe_v1"}
LEGACY_OUTPUT_DIRS = {"outputs/thesis_experiments/dinov3_hpo"}


def report_and_maybe_prune(trial, best_f1: float, epoch: int, pcfg: dict) -> None:
    """Luon trial.report() o MOI epoch cua MOI trial (ke ca trial startup).

    Chi viec QUYET DINH prune moi bi chan cho trial startup / epoch warmup, de MedianPruner
    co lich su so sanh tu trial 0. Raise optuna.TrialPruned neu can dung.
    """
    if trial is None:
        return
    trial.report(best_f1, step=epoch)
    if trial.number < int(pcfg["n_startup_trials"]) or epoch < int(pcfg["n_warmup_steps"]):
        return
    collapsed = epoch >= int(pcfg["collapse_epoch"]) and best_f1 < float(pcfg["collapse_min_f1"])
    if collapsed or trial.should_prune():
        raise optuna.TrialPruned(f"Pruned at epoch {epoch} (best_inner_f1={best_f1:.4f})")


def build_dinov3_llrd_optimizer(
    model: nn.Module,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
    layer_decay: float,
) -> torch.optim.AdamW:
    """Tạo AdamW với Layer-wise LR Decay cho ConvNeXt-Tiny (stem, stages.0..3, head).

    Khi layer_decay == 1.0: mọi tầng backbone nhận đúng backbone_lr, head nhận head_lr (khớp D1).
    """
    net = model.backbone
    buckets: dict[str, list[nn.Parameter]] = {
        "stem": [],
        "stage0": [],
        "stage1": [],
        "stage2": [],
        "stage3": [],
        "head": [],
    }
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("head."):
            buckets["head"].append(p)
        elif name.startswith("stem."):
            buckets["stem"].append(p)
        elif name.startswith("stages.0."):
            buckets["stage0"].append(p)
        elif name.startswith("stages.1."):
            buckets["stage1"].append(p)
        elif name.startswith("stages.2."):
            buckets["stage2"].append(p)
        elif name.startswith("stages.3."):
            buckets["stage3"].append(p)
        else:
            raise ValueError(f"Tham số không thuộc nhóm LLRD đã định nghĩa: {name}")

    lrs = {
        "stem": backbone_lr * (layer_decay**4),
        "stage0": backbone_lr * (layer_decay**3),
        "stage1": backbone_lr * (layer_decay**2),
        "stage2": backbone_lr * (layer_decay**1),
        "stage3": backbone_lr * (layer_decay**0),
        "head": head_lr,
    }
    param_groups = [
        {"name": gname, "params": params, "lr": float(lrs[gname])}
        for gname, params in buckets.items()
        if params
    ]
    all_grouped = [p for g in param_groups for p in g["params"]]
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(all_grouped) == len(set(all_grouped)), "Phát hiện tham số trùng lặp giữa các param groups!"
    assert set(all_grouped) == set(trainable), "Param groups không bao phủ đủ 100% tham số huấn luyện!"
    return torch.optim.AdamW(param_groups, weight_decay=float(weight_decay))


def make_inner_split(cfg: dict, hpo_cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Tạo inner_train / inner_val tách biệt PID chỉ bên trong Figshare split == 'train'."""
    manifest = pd.read_csv(Path(cfg["paths"]["manifest"]), keep_default_na=False)
    manifest["label_id"] = manifest["label_id"].astype(int)
    fig = manifest[manifest["source_dataset"] == "figshare"].copy()

    train_pool = fig[fig["split"] == "train"].sort_values("image_id").reset_index(drop=True)
    official_val = fig[fig["split"] == "val"]
    official_test = fig[fig["split"] == "test"]
    assert len(train_pool) == 2151 and train_pool[PID].nunique() == 162, "Sai kích thước Figshare train pool!"

    icfg = hpo_cfg["inner_split"]
    sgkf = StratifiedGroupKFold(
        n_splits=int(icfg["n_splits"]),
        shuffle=True,
        random_state=int(icfg["seed"]),
    )
    splits_list = list(sgkf.split(train_pool, train_pool["label_id"], train_pool[PID]))
    tr_idx, va_idx = splits_list[int(icfg["val_fold"])]
    inner_train = train_pool.iloc[tr_idx].sort_values("image_id").reset_index(drop=True)
    inner_val = train_pool.iloc[va_idx].sort_values("image_id").reset_index(drop=True)

    # Khẳng định 0% rò rỉ PID & image_id giữa inner_train, inner_val, official_val, official_test
    disjoint(inner_train, inner_val)
    disjoint(inner_train, official_val)
    disjoint(inner_val, official_val)
    disjoint(inner_train, official_test)
    disjoint(inner_val, official_test)
    assert len(inner_train) + len(inner_val) == 2151

    info = {
        "inner_train_samples": len(inner_train),
        "inner_train_pids": int(inner_train[PID].nunique()),
        "inner_val_samples": len(inner_val),
        "inner_val_pids": int(inner_val[PID].nunique()),
        "official_val_excluded": True,
        "official_test_excluded": True,
    }
    return inner_train, inner_val, info


def compute_hpo_objective(morph_ndcg10: float, sem_map: float, hpo_cfg: dict) -> float:
    """Mục tiêu HPO định nghĩa trước: tối đa hóa Morphological nDCG@10 với ràng buộc semantic mAP."""
    ocfg = hpo_cfg["objective"]
    min_map = float(ocfg["semantic_min_map"])
    penalty_w = float(ocfg["penalty_weight"])
    penalty = penalty_w * max(0.0, min_map - float(sem_map))
    return float(morph_ndcg10 - penalty)


def prepare_inner_morphology(inner_train: pd.DataFrame, inner_val: pd.DataFrame) -> dict:
    """Tiền tính đặc trưng hình thái 2D (chỉ 1 lần trên CPU) cho tập nội bộ."""
    gf = extract_morph_features(inner_train)[0]
    qf = extract_morph_features(inner_val)[0]
    model = fit_morph(gf, "main")
    gx = transform_morph(gf, model)
    qx = transform_morph(qf, model)
    return {"gf": gf, "qf": qf, "fit": model, "gx": gx, "qx": qx}


@torch.inference_mode()
def _extract_df_embeddings(
    model: nn.Module,
    df: pd.DataFrame,
    eval_tf,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    model.eval()
    ds = BrainMRIDataset(df, eval_tf, task="cls")
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    parts = []
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        emb = model.extract_features(x.float(), l2_normalize=False).float().cpu().numpy()
        parts.append(emb)
    return normalize(np.concatenate(parts, axis=0))


def evaluate_inner_retrieval(
    model: nn.Module,
    inner_train: pd.DataFrame,
    inner_val: pd.DataFrame,
    eval_tf,
    device: torch.device,
    morph_cache: dict,
) -> dict:
    """Đánh giá Semantic Retrieval (FAISS) và 2D Morphology nDCG@10 trên inner_val vs inner_train."""
    g_emb = _extract_df_embeddings(model, inner_train, eval_tf, device)
    q_emb = _extract_df_embeddings(model, inner_val, eval_tf, device)
    index = build_faiss(g_emb)
    scores, orders = search_faiss(index, q_emb)
    verify_faiss(g_emb, q_emb[: min(8, len(q_emb))], scores[: min(8, len(q_emb))], orders[: min(8, len(q_emb))])

    # Semantic Retrieval (image & patient_diverse)
    rows_img, _ = evaluate_cbir(inner_train, inner_val, orders, scores, "image")
    sum_img, _, _ = aggregate_cbir(rows_img)
    rows_pd, _ = evaluate_cbir(inner_train, inner_val, orders, scores, "patient_diverse")
    sum_pd, _, _ = aggregate_cbir(rows_pd)

    # 2D Morphology Retrieval (main / continuous / within-class)
    gf, qf = morph_cache["gf"], morph_cache["qf"]
    gx, qx = morph_cache["gx"], morph_cache["qx"]
    thresholds = morph_cache["fit"]["thresholds"]
    ndcg10_img, ndcg10_pd = [], []

    for i, r in qf.loc[qf.valid].iterrows():
        cand = np.flatnonzero(gf.valid & gf[LABEL].eq(r[LABEL]))
        if len(cand) == 0:
            continue
        pids = gf[PID].to_numpy()[cand]
        local = np.full(len(inner_train), -1)
        local[cand] = np.arange(len(cand))
        order_in_class = local[orders[i]]
        order_in_class = order_in_class[order_in_class >= 0]

        dist = np.abs(gx[cand] - qx[i]).sum(axis=1)
        gain = morph_gains(dist, thresholds[r[LABEL]], graded=False)

        for diverse, target in ((False, ndcg10_img), (True, ndcg10_pd)):
            ideal = ideal_gains(gain, pids, diverse)
            prefix = (first_per_pid(order_in_class, pids) if diverse else order_in_class)[:10]
            m = morph_metrics(prefix, dist, gain, ideal)
            target.append(float(np.mean(m["ndcg10"])))

    return {
        "inner_P@1": float(sum_img["P@1"]),
        "inner_sem_mAP": float(sum_img["mAP"]),
        "inner_sem_macro_mAP": float(sum_img["macro_mAP"]),
        "inner_sem_pd_mAP": float(sum_pd["mAP"]),
        "inner_morph_ndcg10": float(np.mean(ndcg10_img)),
        "inner_morph_pd_ndcg10": float(np.mean(ndcg10_pd)),
    }


def _build_loaders_from_dfs(
    cfg: dict,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    micro_bs: int,
    seed: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader, object]:
    tf_train = get_transforms(cfg, is_train=True, norm_mode="imagenet")
    tf_eval = get_transforms(cfg, is_train=False, norm_mode="imagenet")
    gen = torch.Generator()
    gen.manual_seed(seed)
    pw = num_workers > 0
    tr_loader = DataLoader(
        BrainMRIDataset(train_df, tf_train, task="cls"),
        batch_size=micro_bs,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=pw,
        worker_init_fn=_seed_worker,
        generator=gen,
        drop_last=False,
    )
    va_loader = DataLoader(
        BrainMRIDataset(val_df, tf_eval, task="cls"),
        batch_size=micro_bs * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=pw,
    )
    return tr_loader, va_loader, tf_eval


def train_and_score_inner(
    cfg: dict,
    hpo_cfg: dict,
    params: dict[str, float],
    inner_train: pd.DataFrame,
    inner_val: pd.DataFrame,
    morph_cache: dict,
    trial_dir: Path,
    trial: optuna.Trial | None = None,
    epochs_override: int | None = None,
    num_workers_override: int | None = None,
) -> tuple[float, dict]:
    """Huấn luyện 1 trial trên inner_train, theo dõi inner_val Macro-F1 và chấm objective nội bộ."""
    seed = int(hpo_cfg["experiment"]["seed"])
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = cfg["labels"]["class_names_3"]
    tcfg = hpo_cfg["training"]
    pcfg = hpo_cfg["optuna"]["pruner"]

    micro_bs = int(tcfg["micro_batch"])
    accum_steps = int(tcfg["accum_steps"])
    assert micro_bs * accum_steps == int(tcfg["effective_batch_size"]) == 32

    epochs = int(epochs_override if epochs_override is not None else tcfg["epochs"])
    warmup = min(int(tcfg["warmup_epochs"]), max(1, epochs))
    patience = int(tcfg["early_stopping_patience"])
    num_workers = int(num_workers_override if num_workers_override is not None else tcfg["num_workers"])

    tr_loader, va_loader, eval_tf = _build_loaders_from_dfs(cfg, inner_train, inner_val, micro_bs, seed, num_workers)
    model = build_classifier("convnext_tiny_dinov3", num_classes=3, cfg=cfg, pretrained=True).to(device)
    optimizer = build_dinov3_llrd_optimizer(
        model,
        backbone_lr=params["backbone_lr"],
        head_lr=params["head_lr"],
        weight_decay=params["weight_decay"],
        layer_decay=params["layer_decay"],
    )
    scheduler = build_warmup_cosine_scheduler(optimizer, total_epochs=epochs, warmup_epochs=warmup)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and bool(tcfg["amp"])))
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    class_weights = compute_class_weights(inner_train["label_id"].tolist(), num_classes=3, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=float(tcfg["label_smoothing"]))
    eval_criterion = nn.CrossEntropyLoss()

    trial_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = trial_dir / "best_inner.pt"
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    best_f1 = -1.0
    best_acc = 0.0
    best_epoch = 0
    no_improve = 0
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(tr_loader, start=1):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda" and bool(tcfg["amp"]))):
                loss = criterion(model(x), y) / accum_window_len(step_idx, len(tr_loader), accum_steps)
            scaler.scale(loss).backward()
            if step_idx % accum_steps == 0 or step_idx == len(tr_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=float(tcfg["grad_clip_norm"]))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        val_m = run_evaluation(model, va_loader, eval_criterion, device, class_names)
        cur_f1 = float(val_m["macro_f1"])
        if cur_f1 > best_f1:
            best_f1 = cur_f1
            best_acc = float(val_m["accuracy"])
            best_epoch = epoch
            no_improve = 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "val_macro_f1": best_f1}, ckpt_path)
        else:
            no_improve += 1

        # Báo cáo & xét prune sau warmup (KHÔNG prune 3 trial đầu: Trial 0, 1, 2 — kể cả collapse)
        try:
            report_and_maybe_prune(trial, best_f1, epoch, pcfg)
        except optuna.TrialPruned:
            del model, optimizer, scaler, tr_loader, va_loader
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            raise

        if no_improve >= patience:
            break

    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    ret = evaluate_inner_retrieval(model, inner_train, inner_val, eval_tf, device, morph_cache)
    objective = compute_hpo_objective(ret["inner_morph_ndcg10"], ret["inner_sem_mAP"], hpo_cfg)

    result = {
        "params": params,
        "best_epoch": best_epoch,
        "epochs_ran": epoch,
        "inner_val_acc": round(best_acc, 4),
        "inner_val_macro_f1": round(best_f1, 4),
        **{k: round(v, 6) for k, v in ret.items()},
        "semantic_constraint_met": ret["inner_sem_mAP"] >= float(hpo_cfg["objective"]["semantic_min_map"]),
        "objective": round(objective, 6),
        "peak_vram_gb": peak_vram_gb,
        "train_sec": round(time.perf_counter() - t0, 2),
    }
    (trial_dir / "trial_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    # Giải phóng checkpoint tạm để tiết kiệm ổ đĩa (~110MB/trial)
    if ckpt_path.exists():
        ckpt_path.unlink()
    del model, optimizer, scaler, tr_loader, va_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return objective, result


def export_optuna_plots(study: optuna.Study, fig_dir: Path) -> None:
    """Xuất biểu đồ Trial History và Parameter Importance (PNG 300 DPI + SVG)."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        return

    # 1. Trial History
    xs = [t.number for t in completed]
    ys = [float(t.value) for t in completed]
    best_so_far = np.maximum.accumulate(ys)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(xs, ys, "o-", color="#2b6cb0", label="Trial Objective")
    ax.plot(xs, best_so_far, "--", color="#2f855a", linewidth=2, label="Best So Far")
    if 0 in xs:
        d1_y = ys[xs.index(0)]
        ax.axhline(d1_y, color="#dd6b20", linestyle=":", linewidth=1.3, label=f"D1 Baseline (Trial 0: {d1_y:.4f})")
    ax.set_xlabel("Trial Number")
    ax.set_ylabel("Objective (Inner Morph nDCG@10 - Penalty)")
    ax.set_title("Optuna TPE Trial History — DINOv3 ConvNeXt-Tiny", fontweight="bold")
    ax.set_xticks(xs)
    ax.legend(fontsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(fig_dir / f"optuna_trial_history.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Parameter Importance (fANOVA / fallback correlation khi ít trial)
    if len(completed) >= 3:
        try:
            imp = optuna.importance.get_param_importances(study)
        except Exception:
            imp = {}
        if imp:
            names = list(imp.keys())[::-1]
            vals = [imp[k] for k in names]
            fig, ax = plt.subplots(figsize=(6.8, 4.0))
            bars = ax.barh(names, vals, color="#4299e1")
            for b in bars:
                w = b.get_width()
                ax.text(w + 0.01, b.get_y() + b.get_height() / 2, f"{w:.3f}", va="center", fontsize=8.5)
            ax.set_xlim(0, max(vals) * 1.18 + 0.05)
            ax.set_xlabel("Importance Score")
            ax.set_title("Hyperparameter Importance (Optuna)", fontweight="bold")
            ax.grid(axis="x", linestyle="--", alpha=0.35)
            plt.tight_layout()
            for ext in ("png", "svg"):
                fig.savefig(fig_dir / f"optuna_param_importance.{ext}", dpi=300, bbox_inches="tight")
            plt.close(fig)


def compute_remaining_budget(study: optuna.Study, max_trials: int) -> int:
    """Tính số trial còn lại trong ngân sách, tính cả trial bị gián đoạn (RUNNING/FAIL/PRUNED/COMPLETE)."""
    consumed = sum(1 for t in study.trials if t.state != optuna.trial.TrialState.WAITING)
    return max(0, int(max_trials) - consumed)


def select_best_candidate(study: optuna.Study, hpo_cfg: dict, smoke: bool = False) -> dict:
    """Chỉ chọn trial COMPLETE, metric hữu hạn và thỏa inner_sem_mAP >= semantic_min_map; so sánh với D1."""
    min_map = float(hpo_cfg["objective"]["semantic_min_map"])
    valid_trials: list[optuna.trial.FrozenTrial] = []
    for t in study.trials:
        if t.state != optuna.trial.TrialState.COMPLETE:
            continue
        obj = t.value
        sem_map = t.user_attrs.get("inner_sem_mAP")
        morph_ndcg = t.user_attrs.get("inner_morph_ndcg10")
        if obj is None or sem_map is None or morph_ndcg is None:
            continue
        if not (np.isfinite(float(obj)) and np.isfinite(float(sem_map)) and np.isfinite(float(morph_ndcg))):
            continue
        if (not smoke) and float(sem_map) < min_map:
            continue
        valid_trials.append(t)

    d1_trial = next((t for t in study.trials if t.number == 0 and t.state == optuna.trial.TrialState.COMPLETE), None)
    d1_summary = (
        {
            "trial": 0,
            "objective": float(d1_trial.value) if d1_trial.value is not None else None,
            "inner_sem_mAP": d1_trial.user_attrs.get("inner_sem_mAP"),
            "inner_morph_ndcg10": d1_trial.user_attrs.get("inner_morph_ndcg10"),
        }
        if d1_trial is not None
        else None
    )

    if not valid_trials:
        return {
            "status": "NO_VALID_CANDIDATE",
            "reason": f"Không có trial COMPLETE nào hữu hạn và thỏa inner_sem_mAP >= {min_map:.3f}.",
            "d1_baseline": d1_summary,
            "valid_trial_count": 0,
            "best_trial_number": None,
            "params": None,
            "metrics": None,
        }

    best_trial = max(valid_trials, key=lambda t: float(t.value))
    beats_d1 = (
        d1_summary is not None
        and d1_summary["objective"] is not None
        and best_trial.number != 0
        and float(best_trial.value) > float(d1_summary["objective"])
    )
    return {
        "status": "VALID_CANDIDATE_FOUND",
        "valid_trial_count": len(valid_trials),
        "best_trial_number": best_trial.number,
        "is_d1_baseline": best_trial.number == 0,
        "beats_d1_on_inner_val": bool(beats_d1),
        "d1_baseline": d1_summary,
        "objective": float(best_trial.value),
        "params": dict(best_trial.params),
        "metrics": dict(best_trial.user_attrs),
    }


def run_study(cfg: dict, hpo_cfg: dict, smoke: bool = False) -> dict:
    """Chạy Optuna TPE study (tối đa 10 trials; hoặc 2 trials x 2 epochs khi smoke)."""
    out_root = Path(hpo_cfg["experiment"]["output_dir"])
    if (hpo_cfg["experiment"]["study_name"] in LEGACY_STUDY_NAMES
            or out_root.as_posix().rstrip("/") in LEGACY_OUTPUT_DIRS):
        raise ValueError("Study/output v1.1 da dong bang; dung configs/dinov3_hpo_v2.yaml (study_name va output_dir moi)")
    run_root = out_root / ("smoke" if smoke else "study")
    run_root.mkdir(parents=True, exist_ok=True)

    inner_train, inner_val, split_info = make_inner_split(cfg, hpo_cfg)
    if smoke:
        # Tập con phân tầng theo lớp & tách biệt PID (4 PID/lớp cho train, 2 PID/lớp cho val)
        tr_parts, va_parts = [], []
        for _, grp in inner_train.groupby(LABEL):
            for _, rows in list(grp.groupby(PID, sort=True))[:4]:
                tr_parts.append(rows.head(4))
        for _, grp in inner_val.groupby(LABEL):
            for _, rows in list(grp.groupby(PID, sort=True))[:2]:
                va_parts.append(rows.head(3))
        inner_train = pd.concat(tr_parts, ignore_index=True)
        inner_val = pd.concat(va_parts, ignore_index=True)
        disjoint(inner_train, inner_val)

    morph_cache = prepare_inner_morphology(inner_train, inner_val)
    (run_root / "inner_split_info.json").write_text(json.dumps(split_info, indent=2), encoding="utf-8")

    ocfg = hpo_cfg["optuna"]
    pcfg = ocfg["pruner"]
    max_trials = 2 if smoke else int(ocfg["n_trials"])
    assert max_trials <= 10, "Ràng buộc bắt buộc: tối đa 10 trials!"

    storage = f"sqlite:///{(run_root / 'optuna_study.db').as_posix()}"
    sampler = optuna.samplers.TPESampler(
        seed=int(hpo_cfg["experiment"]["seed"]),
        n_startup_trials=int(ocfg.get("sampler_startup_trials", 3)),
    )
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=int(pcfg["n_startup_trials"]),
        n_warmup_steps=int(pcfg["n_warmup_steps"]),
        interval_steps=int(pcfg["interval_steps"]),
    )
    study = optuna.create_study(
        study_name=hpo_cfg["experiment"]["study_name"] + ("_smoke" if smoke else ""),
        storage=storage,
        load_if_exists=True,
        direction=str(ocfg["direction"]),
        sampler=sampler,
        pruner=pruner,
    )

    # Nạp D1 baseline làm Trial 0 nếu study mới khởi tạo
    if len(study.trials) == 0:
        study.enqueue_trial(dict(hpo_cfg["baseline_d1"]), user_attrs={"is_d1_baseline": True})

    scfg = hpo_cfg["search_space"]
    study_t0 = time.perf_counter()

    def objective_fn(trial: optuna.Trial) -> float:
        params = {
            "backbone_lr": trial.suggest_float("backbone_lr", float(scfg["backbone_lr"]["low"]), float(scfg["backbone_lr"]["high"]), log=True),
            "head_lr": trial.suggest_float("head_lr", float(scfg["head_lr"]["low"]), float(scfg["head_lr"]["high"]), log=True),
            "weight_decay": trial.suggest_float("weight_decay", float(scfg["weight_decay"]["low"]), float(scfg["weight_decay"]["high"]), log=True),
            "layer_decay": trial.suggest_float("layer_decay", float(scfg["layer_decay"]["low"]), float(scfg["layer_decay"]["high"]), log=False),
        }
        print(f"\n[HPO Trial {trial.number}/{max_trials-1}] params={params}", flush=True)
        obj, res = train_and_score_inner(
            cfg=cfg,
            hpo_cfg=hpo_cfg,
            params=params,
            inner_train=inner_train,
            inner_val=inner_val,
            morph_cache=morph_cache,
            trial_dir=run_root / f"trial_{trial.number:02d}",
            trial=trial,
            epochs_override=2 if smoke else None,
            num_workers_override=0 if smoke else None,
        )
        for k, v in res.items():
            if k != "params":
                trial.set_user_attr(k, v)
        print(
            f"  -> [Trial {trial.number}] obj={obj:.5f} | morph_ndcg10={res['inner_morph_ndcg10']:.4f} | "
            f"sem_mAP={res['inner_sem_mAP']:.4f} | val_F1={res['inner_val_macro_f1']:.4f} | "
            f"ep={res['best_epoch']}/{res['epochs_ran']} | {res['train_sec']:.1f}s",
            flush=True,
        )
        return obj

    remaining = compute_remaining_budget(study, max_trials)
    if remaining > 0:
        study.optimize(objective_fn, n_trials=remaining)
    total_gpu_sec = round(time.perf_counter() - study_t0, 2)
    assert len(study.trials) <= max_trials, f"Vượt ngân sách {max_trials} trials (có {len(study.trials)})!"

    rows = []
    for t in study.trials:
        rows.append({
            "trial": t.number,
            "state": t.state.name,
            "is_d1_baseline": t.number == 0,
            "objective": t.value,
            **t.params,
            "best_epoch": t.user_attrs.get("best_epoch"),
            "inner_val_macro_f1": t.user_attrs.get("inner_val_macro_f1"),
            "inner_sem_mAP": t.user_attrs.get("inner_sem_mAP"),
            "inner_sem_pd_mAP": t.user_attrs.get("inner_sem_pd_mAP"),
            "inner_morph_ndcg10": t.user_attrs.get("inner_morph_ndcg10"),
            "inner_morph_pd_ndcg10": t.user_attrs.get("inner_morph_pd_ndcg10"),
            "semantic_constraint_met": t.user_attrs.get("semantic_constraint_met"),
            "peak_vram_gb": t.user_attrs.get("peak_vram_gb"),
            "train_sec": t.user_attrs.get("train_sec"),
        })
    df_trials = pd.DataFrame(rows)
    df_trials.to_csv(run_root / "trials.csv", index=False)

    best_payload = select_best_candidate(study, hpo_cfg, smoke=smoke)
    best_payload.update({
        "git_commit": get_git_commit(),
        "smoke": smoke,
        "total_trials_recorded": len(study.trials),
        "wall_clock_sec": total_gpu_sec,
        "sum_trial_gpu_sec": round(float(df_trials["train_sec"].dropna().sum()), 2),
    })
    (run_root / "best_config.json").write_text(json.dumps(best_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if not smoke:
        export_optuna_plots(study, out_root / "figures")

    if best_payload["status"] != "VALID_CANDIDATE_FOUND":
        print(f"\n=== HPO DỪNG: {best_payload['reason']} ===", flush=True)
        return best_payload
    print(
        f"\n=== HPO {'SMOKE ' if smoke else ''}HOÀN TẤT | Best Trial #{best_payload['best_trial_number']} | "
        f"obj={best_payload['objective']:.5f} | GPU={best_payload['sum_trial_gpu_sec']}s ===",
        flush=True,
    )
    return best_payload


def retrain_and_evaluate(cfg: dict, hpo_cfg: dict) -> None:
    """Huấn luyện lại cấu hình tốt nhất trên toàn bộ 2.151 Train và đánh giá trên Validation chính (KHÔNG mở Test)."""
    lock = verify_lock(read_config(LOCKED_MORPH_CFG))
    out_root = Path(hpo_cfg["experiment"]["output_dir"])
    best_cfg = json.loads((out_root / "study" / "best_config.json").read_text(encoding="utf-8"))
    params = best_cfg["params"]

    seed = int(hpo_cfg["experiment"]["seed"])
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = cfg["labels"]["class_names_3"]
    tcfg = hpo_cfg["training"]

    # Tải Train (2.151) và Official Validation (458) — KHÔNG nạp Test
    g_df, q_df = splits(cfg["paths"]["manifest"], "val")
    g_df["label_id"] = g_df["label_id"].astype(int)
    q_df["label_id"] = q_df["label_id"].astype(int)
    disjoint(g_df, q_df)

    micro_bs = int(tcfg["micro_batch"])
    accum_steps = int(tcfg["accum_steps"])
    epochs = int(tcfg["epochs"])
    warmup = int(tcfg["warmup_epochs"])
    patience = int(tcfg["early_stopping_patience"])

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

    run_dir = out_root / "retrain_cls"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config_snapshot.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    ckpt_path = run_dir / "best_model.pt"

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
        history.append({
            "epoch": epoch,
            "train_loss": round(run_loss / max(n_seen, 1), 4),
            "val_loss": val_m["loss"],
            "val_acc": val_m["accuracy"],
            "val_macro_f1": val_m["macro_f1"],
            "val_ece": val_m["ece"],
            "epoch_sec": round(time.perf_counter() - ep_t0, 2),
        })
        improved = val_m["macro_f1"] > best_f1
        if improved:
            best_f1 = val_m["macro_f1"]
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "model_name": "convnext_tiny_dinov3",
                "num_classes": 3,
                "class_names": class_names,
                "epoch": epoch,
                "val_macro_f1": best_f1,
                "hpo_params": params,
                "state_dict": model.state_dict(),
            }, ckpt_path)
        else:
            no_improve += 1
        print(
            f"  [Retrain] Ep {epoch:02d}/{epochs:02d} | val_acc={val_m['accuracy']*100:5.2f}% | "
            f"val_F1={val_m['macro_f1']*100:5.2f}% | ECE={val_m['ece']:.4f}{' *' if improved else ''}",
            flush=True,
        )
        if no_improve >= patience:
            break

    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    best_val = run_evaluation(model, va_loader, eval_criterion, device, class_names)
    summary = {
        "model_name": "convnext_tiny_dinov3_hpo",
        "hpo_best_trial": best_cfg["best_trial_number"],
        "hpo_params": params,
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "peak_vram_gb": peak_vram_gb,
        "train_time_sec": round(time.perf_counter() - t0, 2),
        "val_metrics": {k: v for k, v in best_val.items() if not k.startswith("_")},
        "test_metrics": None,
        "git_commit": get_git_commit(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    del model, optimizer, scaler, tr_loader, va_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Đánh giá Global Retrieval trên Official Validation (2.151 Train / 458 Val)
    hpo_id = hpo_cfg["experiment"]["hpo_model_id"]
    rc = read_config("configs/retrieval_modern.yaml")
    rc["checkpoints"][hpo_id] = ckpt_path.as_posix()
    global_val = out_root / "global_retrieval" / "val"
    run_global_cbir(hpo_id, global_val / hpo_id, g_df, q_df, cfg, rc, device)
    pd.read_csv(global_val / hpo_id / "summary.csv").to_csv(global_val / "summary.csv", index=False)
    check_global_run(global_val, [hpo_id])

    # Đánh giá 2D Morphology (4.4.3-modern-v1) so sánh HPO vs D1 vs ConvNeXt V1
    morph_cfg = read_config("configs/morphology_modern.yaml")
    for field in ("seed", "random_repeats", "bootstrap_repeats"):
        assert morph_cfg[field] == lock[field]
    enc_dirs = {
        "convnext_tiny": morph_cfg["encoders"]["convnext_tiny"],
        "convnext_tiny_dinov3_d1": "outputs/dinov3_ablation/global/val/convnext_tiny_dinov3_d1",
        hpo_id: (global_val / hpo_id).as_posix(),
    }
    morph_cfg["encoders"] = enc_dirs
    morph_cfg["output"] = (out_root / "morphology").as_posix()
    (out_root / "morphology_hpo.yaml").write_text(yaml.safe_dump(morph_cfg), encoding="utf-8")
    morph_out = Path(morph_cfg["output"]) / morph_cfg["version"] / "validation"
    evaluate_modern(morph_cfg, list(enc_dirs.keys()), smoke=False, out=morph_out)
    check_modern(morph_out, morph_cfg)

    # Tổng hợp bảng so sánh cuối cùng HPO vs D1 vs ConvNeXt V1
    msum = pd.read_csv(morph_out / "summary.csv").query("variant == 'main' and gain == 'continuous'")
    m_img = msum[msum["mode"] == "image"].set_index("model")
    m_pd = msum[msum["mode"] == "patient_diverse"].set_index("model")
    comp_rows = []
    for name, folder in enc_dirs.items():
        s = pd.read_csv(Path(folder) / "summary.csv").set_index("mode")
        comp_rows.append({
            "model": name,
            "sem_P@1": round(float(s.loc["image", "P@1"]), 4),
            "sem_mAP": round(float(s.loc["image", "mAP"]), 4),
            "sem_Macro_mAP": round(float(s.loc["image", "macro_mAP"]), 4),
            "sem_PD_mAP": round(float(s.loc["patient_diverse", "mAP"]), 4),
            "morph_ndcg5": round(float(m_img.loc[name, "ndcg5"]), 4),
            "morph_ndcg10": round(float(m_img.loc[name, "ndcg10"]), 4),
            "morph_macro_ndcg10": round(float(m_img.loc[name, "macro_ndcg10"]), 4),
            "morph_dist10": round(float(m_img.loc[name, "distance10"]), 4),
            "morph_delta_random": round(float(m_img.loc[name, "delta_random"]), 4),
            "morph_PD_ndcg10": round(float(m_pd.loc[name, "ndcg10"]), 4),
            "latency_median_ms": round(float(s.loc["image", "total_median_ms"]), 2),
            "peak_vram_MiB": round(float(s.loc["image", "peak_vram_MiB"]), 2),
        })
    df_comp = pd.DataFrame(comp_rows)
    df_comp["pareto_optimal"] = [
        not ((df_comp["sem_mAP"] >= r.sem_mAP) & (df_comp["morph_ndcg10"] >= r.morph_ndcg10) &
             ((df_comp["sem_mAP"] > r.sem_mAP) | (df_comp["morph_ndcg10"] > r.morph_ndcg10))).any()
        for r in df_comp.itertuples()
    ]
    df_comp.to_csv(out_root / "final_val_comparison.csv", index=False)
    (out_root / "final_val_comparison.json").write_text(json.dumps(df_comp.to_dict("records"), indent=2), encoding="utf-8")
    print("\n=== SO SÁNH VALIDATION CHÍNH: HPO vs D1 vs ConvNeXt V1 ===")
    print(df_comp.to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hpo-config", default=str(DEFAULT_HPO_CFG))
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--mode", choices=["smoke", "run", "retrain"], required=True)
    args = ap.parse_args()
    cfg = read_config(args.config)
    hpo_cfg = read_config(args.hpo_config)
    if args.mode == "smoke":
        run_study(cfg, hpo_cfg, smoke=True)
    elif args.mode == "run":
        run_study(cfg, hpo_cfg, smoke=False)
    elif args.mode == "retrain":
        retrain_and_evaluate(cfg, hpo_cfg)


if __name__ == "__main__":
    main()

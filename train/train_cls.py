"""Khung huấn luyện & đánh giá chuẩn Tác vụ A (Phân lớp u não) trên GPU RTX 3050 6GB.

Hỗ trợ các chế độ:
  - standard:         Huấn luyện & đánh giá trên split chuẩn 70/15/15 tách biệt PID.
  - leakage_control:  Thí nghiệm đối chứng chia ngẫu nhiên theo lát cắt (random_split) trên Figshare.
  - cv5:              Kiểm chứng chéo 5-fold nghiêm ngặt theo PID trên Figshare (báo cáo mean ± std).
  - week3_suite:      Chạy trọn bộ thực nghiệm Tuần 3 cho ResNet-50 (standard + leakage_control + cv5)
                      và xuất biểu đồ đối chứng rò rỉ phục vụ báo cáo khóa luận.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.dataset import build_dataloaders  # noqa: E402
from models.classifiers import DINOV3_ABLATIONS, build_classifier  # noqa: E402
from train.metrics_cls import evaluate_classification, plot_confusion_and_reliability  # noqa: E402
from train.utils import accum_window_len, compute_class_weights, create_run_dir, get_git_commit, seed_everything  # noqa: E402


@torch.inference_mode()
def run_evaluation(model: nn.Module, loader, criterion: nn.Module, device: torch.device, class_names: list[str]) -> dict:
    model.eval()
    total_loss = 0.0
    total_n = 0
    all_probs, all_labels = [], []

    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(x)
            loss = criterion(logits, y)
        probs = torch.softmax(logits.float(), dim=-1)
        bs = y.size(0)
        total_loss += float(loss.item()) * bs
        total_n += bs
        all_probs.append(probs.cpu().numpy())
        all_labels.append(y.cpu().numpy())

    probs_np = np.concatenate(all_probs, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    metrics = evaluate_classification(probs_np, labels_np, class_names)
    metrics["loss"] = round(total_loss / max(total_n, 1), 4)
    return metrics


def build_warmup_cosine_scheduler(optimizer: torch.optim.Optimizer, total_epochs: int, warmup_epochs: int):
    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def dinov3_optimizer(model, head_lr, wd):
    net = model.backbone
    if model.model_name == "convnext_tiny_dinov3_d2":
        net.stem.requires_grad_(False)
        net.stages[:3].requires_grad_(False)
    body = [p for name, p in net.named_parameters() if p.requires_grad and not name.startswith("head.")]
    return torch.optim.AdamW([
        dict(params=body, lr=DINOV3_ABLATIONS[model.model_name], name="backbone"),
        dict(params=net.head.parameters(), lr=head_lr, name="head"),
    ], weight_decay=wd)


def train_single_run(
    cfg: dict,
    model_name: str,
    source: str = "figshare",
    split_col: str = "split",
    fold: int | None = None,
    random_split_leakage_control: bool = False,
    seed: int = 42,
    epochs_override: int | None = None,
    num_workers: int = 2,
    run_tag: str = "",
    dev_control: str | None = None,
    evaluate_test: bool = True,
) -> dict:
    """Thực thi 1 lượt huấn luyện đầy đủ, chọn best checkpoint trên val và chỉ mở test đúng 1 lần cuối."""
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class_names = cfg["labels"]["class_names_3"] if source == "figshare" else cfg["labels"]["class_names_4"]
    num_classes = len(class_names)

    model = build_classifier(model_name, num_classes=num_classes, cfg=cfg, pretrained=True).to(device)
    mcfg_cls = cfg["models"][model_name]["cls"]
    micro_bs = int(mcfg_cls["micro_batch"])
    accum_steps = int(mcfg_cls["accum_steps"])
    assert micro_bs * accum_steps == int(cfg["train"]["effective_batch_size"]), "Sai lệch Effective Batch Size = 32!"

    train_loader, val_loader, test_loader, split_info = build_dataloaders(
        cfg=cfg,
        source=source,
        split_col=split_col,
        fold=fold,
        random_split_leakage_control=random_split_leakage_control,
        norm_mode=model.norm_mode,
        batch_size=micro_bs,
        task="cls",
        seed=seed,
        num_workers=num_workers,
        dev_control=dev_control,
    )

    tag_parts = [model_name, source]
    if dev_control:
        tag_parts.append(f"devctrl_{dev_control}")
    elif random_split_leakage_control:
        tag_parts.append("random_split_leakage_control")
    elif fold is not None:
        tag_parts.append(f"fold{fold}")
    else:
        tag_parts.append(split_col)
    tag_parts.append(f"s{seed}")
    if run_tag:
        tag_parts.append(run_tag)

    base_out = Path(cfg["paths"]["outputs_dir"]) / "cls"
    run_dir = create_run_dir(base_out, "_".join(tag_parts))
    (run_dir / "config_snapshot.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")

    tcfg = cfg["train"]
    epochs = int(epochs_override if epochs_override is not None else tcfg["epochs"])
    patience = int(tcfg["early_stopping"]["patience"])
    lr = float(mcfg_cls["lr"])
    wd = float(tcfg["optimizer"]["weight_decay"])
    grad_clip = float(tcfg["grad_clip_norm"])

    class_weights = compute_class_weights(split_info["train_labels"], num_classes=num_classes, device=device)
    del split_info["train_labels"]
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=float(tcfg["label_smoothing"]))
    eval_criterion = nn.CrossEntropyLoss()

    if model_name in DINOV3_ABLATIONS:
        optimizer = dinov3_optimizer(model, lr, wd)
    else:
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=wd)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_m = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_m = sum(p.numel() for p in trainable_params) / 1e6

    scheduler = build_warmup_cosine_scheduler(optimizer, total_epochs=epochs, warmup_epochs=int(tcfg["scheduler"]["warmup_epochs"]))
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"\n=== BẮT ĐẦU RUN: {run_dir.name} | BS={micro_bs}x{accum_steps}=32 | "
        f"Params={trainable_m:.2f}M/{total_m:.2f}M | Mode={split_info['split_mode']} ===",
        flush=True,
    )

    best_val_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    history_rows = []
    ckpt_path = run_dir / "best_model.pt"
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        epoch_lrs = [group["lr"] for group in optimizer.param_groups]
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_seen = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                logits = model(x)
                raw_loss = criterion(logits, y)
                loss = raw_loss / accum_window_len(step_idx, len(train_loader), accum_steps)

            scaler.scale(loss).backward()
            bs = y.size(0)
            running_loss += float(raw_loss.item()) * bs
            n_seen += bs

            if step_idx % accum_steps == 0 or step_idx == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        val_metrics = run_evaluation(model, val_loader, eval_criterion, device, class_names)
        train_loss = running_loss / max(n_seen, 1)
        cur_lr = optimizer.param_groups[0]["lr"]
        ep_sec = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "lr": round(cur_lr, 7),
            "train_loss": round(train_loss, 4),
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_ece": val_metrics["ece"],
            "epoch_sec": round(ep_sec, 2),
        }
        if model_name in DINOV3_ABLATIONS:
            row.update(lr=epoch_lrs[0], head_lr=epoch_lrs[1],
                       optimizer_steps=int(optimizer.state[trainable_params[0]]["step"]))
        history_rows.append(row)

        improved = val_metrics["macro_f1"] > best_val_f1
        if improved:
            best_val_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "model_name": model_name,
                    "num_classes": num_classes,
                    "class_names": class_names,
                    "epoch": epoch,
                    "val_macro_f1": best_val_f1,
                    "state_dict": model.state_dict(),
                },
                ckpt_path,
            )
        else:
            no_improve += 1

        mark = " *" if improved else ""
        print(
            f"  Ep {epoch:02d}/{epochs:02d} | tr_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} "
            f"| val_acc={val_metrics['accuracy']*100:5.2f}% | val_F1={val_metrics['macro_f1']*100:5.2f}% "
            f"| ECE={val_metrics['ece']:.4f} | {ep_sec:.1f}s{mark}",
            flush=True,
        )

        if no_improve >= patience:
            print(f"  [Early Stopping] Dừng tại epoch {epoch} (tốt nhất tại epoch {best_epoch}: val_F1={best_val_f1*100:.2f}%)", flush=True)
            break

    total_train_sec = round(time.perf_counter() - t_start, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated(device) / (1024**3), 3) if device.type == "cuda" else 0.0

    # Ghi history.csv
    with open(run_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history_rows[0].keys()))
        writer.writeheader()
        writer.writerows(history_rows)

    # Nạp lại checkpoint tốt nhất trên val để đánh giá khóa 1 lần duy nhất trên test
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    best_val_metrics = run_evaluation(model, val_loader, eval_criterion, device, class_names)
    test_metrics = None
    if evaluate_test:
        test_metrics = run_evaluation(model, test_loader, eval_criterion, device, class_names)

    # Bỏ _calibration_bins thô khi ghi tóm tắt gọn
    val_clean = {k: v for k, v in best_val_metrics.items() if not k.startswith("_")}
    test_clean = {k: v for k, v in test_metrics.items() if not k.startswith("_")} if test_metrics is not None else None

    summary = {
        "run_dir": run_dir.as_posix(),
        "model_name": model_name,
        "source": source,
        "seed": seed,
        "git_commit": get_git_commit(),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "split_info": split_info,
        "total_params_M": round(total_m, 2),
        "trainable_params_M": round(trainable_m, 2),
        "best_epoch": best_epoch,
        "epochs_ran": len(history_rows),
        "train_time_sec": total_train_sec,
        "peak_vram_gb": peak_vram_gb,
        "val_metrics": val_clean,
        "test_metrics": test_clean,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if test_metrics is not None:
        plot_confusion_and_reliability(
            test_metrics,
            class_names,
            run_dir / "test_confusion_reliability.png",
            title=f"{model_name} ({split_info['split_mode']}) — Tập Kiểm thử (Test)",
        )

    result_name, result = ("TEST", test_clean) if test_clean is not None else ("VAL", val_clean)
    print(
        f"--> KẾT QUẢ {result_name} [{run_dir.name}]: Acc={result['accuracy']*100:.2f}% | "
        f"Macro-F1={result['macro_f1']*100:.2f}% | ECE={result['ece']:.4f} | "
        f"VRAM={peak_vram_gb:.2f}GB | Time={total_train_sec/60:.1f}m",
        flush=True,
    )

    del model, optimizer, scaler, train_loader, val_loader, test_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


def plot_leakage_comparison(pat_sum: dict, rnd_sum: dict, cv_agg: dict, out_path: Path) -> None:
    """Vẽ biểu đồ đối chứng trực tiếp hiệu ứng rò rỉ dữ liệu trên ResNet-50 (Figshare)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Panel A: Accuracy & Macro-F1 (%)
    ax = axes[0]
    labels = [
        "Random Split\n(Có rò rỉ bệnh nhân)",
        "Patient Split 70/15/15\n(0% rò rỉ PID)",
        f"5-Fold Patient CV\n(Mean ± Std)",
    ]
    accs = [
        rnd_sum["test_metrics"]["accuracy"] * 100,
        pat_sum["test_metrics"]["accuracy"] * 100,
        cv_agg["accuracy_mean"] * 100,
    ]
    f1s = [
        rnd_sum["test_metrics"]["macro_f1"] * 100,
        pat_sum["test_metrics"]["macro_f1"] * 100,
        cv_agg["macro_f1_mean"] * 100,
    ]
    acc_err = [0.0, 0.0, cv_agg["accuracy_std"] * 100]
    f1_err = [0.0, 0.0, cv_agg["macro_f1_std"] * 100]

    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, accs, width=w, yerr=acc_err, capsize=4, label="Accuracy (%)", color=["#e53e3e", "#2b6cb0", "#2c5282"])
    b2 = ax.bar(x + w / 2, f1s, width=w, yerr=f1_err, capsize=4, label="Macro-F1 (%)", color=["#fc8181", "#63b3ed", "#4299e1"])
    for bars, errs in ((b1, acc_err), (b2, f1_err)):
        for r, err in zip(bars, errs):
            h = r.get_height()
            ax.text(r.get_x() + r.get_width() / 2, h + err + 0.7, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(75, 104)
    ax.set_ylabel("Điểm số đánh giá (%)")
    ax.set_title("(A) Sụt giảm hiệu năng ảo khi tách biệt bệnh nhân", fontweight="bold", fontsize=10.5)
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Tỷ lệ lỗi thực tế (1 - Accuracy) & Tỷ lệ đoán sai quá tự tin (Conf > 0.90)
    ax2 = axes[1]
    err_rates = [100.0 - a for a in accs]
    hc_rnd = 100.0 * rnd_sum["test_metrics"]["high_conf_errors_gt090"] / rnd_sum["split_info"]["test_samples"]
    hc_pat = 100.0 * pat_sum["test_metrics"]["high_conf_errors_gt090"] / pat_sum["split_info"]["test_samples"]
    hc_cv = float(np.mean([
        100.0 * fs["test_metrics"]["high_conf_errors_gt090"] / fs["split_info"]["test_samples"]
        for fs in cv_agg.get("_folds_ref", [])
    ])) if "_folds_ref" in cv_agg else 0.0
    hc_rates = [hc_rnd, hc_pat, hc_cv]

    b3 = ax2.bar(x - w / 2, err_rates, width=w, label="Tỷ lệ lỗi chung Error Rate (%)", color="#dd6b20")
    b4 = ax2.bar(x + w / 2, hc_rates, width=w, label="Lỗi quá tự tin Conf > 0.90 (%)", color="#805ad5")
    for bars in (b3, b4):
        for r in bars:
            h = r.get_height()
            ax2.text(r.get_x() + r.get_width() / 2, h + 0.25, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, max(err_rates) * 1.28 + 1.0)
    ax2.set_ylabel("Tỷ lệ phần trăm trên tập Test (%)")
    ratio_cv = err_rates[2] / max(err_rates[0], 1e-4)
    ratio_sp = err_rates[1] / max(err_rates[0], 1e-4)
    ax2.set_title(f"(B) Lỗi thực tế tăng {ratio_cv:.1f}×–{ratio_sp:.1f}× & rủi ro đoán sai tự tin cao", fontweight="bold", fontsize=10.5)
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Thí nghiệm Đối chứng Rò rỉ Bệnh nhân trên ResNet-50 (Figshare — 3.064 ảnh / 233 PID)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def resolve_test_policy(mode: str, smoke: bool, eval_test: bool, val_only: bool) -> bool:
    """Quyet dinh co cham Test hay khong; raise ValueError TRUOC khi train neu cau hinh khong hop le.

    Bat buoc chon tuong minh --eval-test hoac --val-only (smoke ngam hieu val-only).
    cv5/week3_suite tong hop test_metrics cua tung fold nen khong dung duoc voi --val-only.
    """
    if eval_test and (val_only or smoke):
        raise ValueError("--eval-test mau thuan voi --val-only/--smoke")
    if smoke:
        return False
    if val_only:
        if mode in ("cv5", "week3_suite"):
            raise ValueError(f"mode={mode} can test_metrics: dung --eval-test, khong dung --val-only")
        return False
    if not eval_test:
        raise ValueError("Thieu co: phai truyen --eval-test (cham Test) hoac --val-only (khoa Test)")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--model", type=str, default="resnet50")
    parser.add_argument("--source", type=str, default="figshare")
    parser.add_argument("--split_col", type=str, default="split")
    parser.add_argument("--mode", type=str, default="standard", choices=["standard", "leakage_control", "dev_control", "cv5", "week3_suite"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--smoke", action="store_true", help="Chạy thử một epoch, chỉ đánh giá validation")
    parser.add_argument("--val-only", action="store_true", help="Khóa tập Test (không đánh giá test cuối run)")
    parser.add_argument("--eval-test", action="store_true", help="Cho phép đánh giá Test cuối run (bắt buộc chọn --eval-test hoặc --val-only)")
    parser.add_argument("--run-tag", type=str, default="", help="Nhãn phụ gắn vào tên thư mục run")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    try:
        eval_test = resolve_test_policy(args.mode, args.smoke, args.eval_test, args.val_only)
    except ValueError as exc:
        parser.error(str(exc))  # thoat truoc khi nap model/du lieu
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    seed = int(args.seed if args.seed is not None else cfg["project"]["seeds"][0])

    if args.mode == "standard":
        tag = "SMOKE1ep" if args.smoke else args.run_tag
        train_single_run(
            cfg, args.model, source=args.source, split_col=args.split_col, seed=seed,
            epochs_override=1 if args.smoke else args.epochs, num_workers=args.workers,
            run_tag=tag, evaluate_test=eval_test,
        )
        return

    if args.mode == "dev_control":
        # Đối chứng rò rỉ trên pool phát triển (train+val M1, 196 PID); KHÔNG nạp test chính.
        out = {}
        for arm in ("patient", "random"):
            out[arm] = train_single_run(cfg, args.model, source="figshare", seed=seed, epochs_override=args.epochs, num_workers=args.workers, dev_control=arm, evaluate_test=eval_test)
        p = Path(cfg["paths"]["outputs_dir"]) / "cls" / f"devctrl_{args.model}_s{seed}_summary.json"
        p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Đã lưu {p}", flush=True)
        return

    if args.mode == "leakage_control":
        train_single_run(cfg, args.model, source="figshare", random_split_leakage_control=True, seed=seed, epochs_override=args.epochs, num_workers=args.workers, evaluate_test=eval_test)
        return

    if args.mode in ("cv5", "week3_suite"):
        pat_sum = None
        rnd_sum = None
        if args.mode == "week3_suite":
            pat_sum = train_single_run(cfg, args.model, source="figshare", split_col="split", seed=seed, epochs_override=args.epochs, num_workers=args.workers, run_tag="main", evaluate_test=eval_test)
            rnd_sum = train_single_run(cfg, args.model, source="figshare", random_split_leakage_control=True, seed=seed, epochs_override=args.epochs, num_workers=args.workers, evaluate_test=eval_test)

        fold_summaries = []
        for k in range(5):
            s = train_single_run(cfg, args.model, source="figshare", fold=k, seed=seed, epochs_override=args.epochs, num_workers=args.workers, evaluate_test=eval_test)
            fold_summaries.append(s)

        keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_roc_auc", "ece"]
        cv_agg = {}
        for key in keys:
            vals = [fs["test_metrics"][key] for fs in fold_summaries]
            cv_agg[f"{key}_mean"] = round(float(np.mean(vals)), 4)
            cv_agg[f"{key}_std"] = round(float(np.std(vals, ddof=1)), 4)
        for cls_name in cfg["labels"]["class_names_3"]:
            vals = [fs["test_metrics"]["per_class_f1"][cls_name] for fs in fold_summaries]
            cv_agg[f"f1_{cls_name}_mean"] = round(float(np.mean(vals)), 4)
            cv_agg[f"f1_{cls_name}_std"] = round(float(np.std(vals, ddof=1)), 4)

        out_cls = Path(cfg["paths"]["outputs_dir"]) / "cls"
        suite_payload = {
            "model_name": args.model,
            "seed": seed,
            "git_commit": get_git_commit(),
            "patient_split_70_15_15": pat_sum,
            "random_split_leakage_control": rnd_sum,
            "cv5_patient_disjoint": {
                "aggregate": cv_agg,
                "folds": fold_summaries,
            },
        }
        out_json = out_cls / f"week3_{args.model}_suite_summary.json"
        out_json.write_text(json.dumps(suite_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== TỔNG HỢP 5-FOLD CV ({args.model}) ===", flush=True)
        print(
            f"  Acc: {cv_agg['accuracy_mean']*100:.2f}% ± {cv_agg['accuracy_std']*100:.2f}% | "
            f"Macro-F1: {cv_agg['macro_f1_mean']*100:.2f}% ± {cv_agg['macro_f1_std']*100:.2f}% | "
            f"ECE: {cv_agg['ece_mean']:.4f} ± {cv_agg['ece_std']:.4f}",
            flush=True,
        )
        if pat_sum is not None and rnd_sum is not None:
            fig_path = out_cls / "fig_week3_leakage_control.png"
            plot_leakage_comparison(pat_sum, rnd_sum, cv_agg, fig_path)
            print(f"  Đã xuất biểu đồ đối chứng rò rỉ: {fig_path}", flush=True)
        print(f"  Đã lưu tổng hợp Tuần 3: {out_json}", flush=True)


if __name__ == "__main__":
    main()

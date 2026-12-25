"""Smoke test & VRAM benchmark cho ConvNeXt V2-Tiny và DINOv3 ConvNeXt-Tiny trên RTX 3050 6GB.

Kiểm tra:
  1. Phiên bản môi trường (PyTorch, CUDA, timm, faiss, huggingface_hub) và giấy phép mô hình.
  2. VRAM đỉnh khi fine-tune (AMP FP16 + GradScaler + Gradient Accumulation, Effective BS = 32).
  3. Độ trễ suy luận (FP32, BS=1) và tính hữu hạn / chuẩn L2 của vector embedding 768 chiều.
  4. Lưu kết quả đo thực tế vào outputs/thesis_experiments/modern_encoder_comparison/smoke_compatibility.json & vram_benchmark.csv.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import faiss
import huggingface_hub
import numpy as np
import timm
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.classifiers import MODERN_CONVNEXT_REGISTRY, build_classifier  # noqa: E402
from train.utils import get_git_commit, seed_everything  # noqa: E402


def benchmark_finetune(model_name: str, cfg: dict, micro_bs: int, grad_ckpt: bool, device: torch.device) -> dict:
    """Đo VRAM đỉnh (GB) và thời gian mỗi micro-step với Effective BS = 32 (AMP FP16)."""
    eff_bs = int(cfg["train"]["effective_batch_size"])
    assert eff_bs % micro_bs == 0
    accum_steps = eff_bs // micro_bs

    local_cfg = yaml.safe_load(yaml.safe_dump(cfg))
    local_cfg["models"].setdefault(model_name, {}).setdefault("cls", {})["grad_checkpointing"] = grad_ckpt

    model = build_classifier(model_name, num_classes=3, cfg=local_cfg, pretrained=True).to(device).train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    x = torch.randn(micro_bs, 3, 224, 224, device=device)
    y = torch.randint(0, 3, (micro_bs,), device=device)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    losses = []
    # Chạy 1 full effective step (accum_steps micro-steps) + 1 warm-up step
    for step_idx in range(1, accum_steps + 2):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(x)
            raw_loss = criterion(logits, y)
            loss = raw_loss / accum_steps
        scaler.scale(loss).backward()
        losses.append(float(raw_loss.item()))
        if step_idx % accum_steps == 0 or step_idx == accum_steps + 1:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) / (accum_steps + 1) * 1000.0
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3) if device.type == "cuda" else 0.0

    # Kiểm tra forward/backward FP32 để xác nhận không có NaN/Inf cấu trúc trong gradient
    optimizer.zero_grad(set_to_none=True)
    logits_fp32 = model(x.float())
    loss_fp32 = criterion(logits_fp32, y)
    loss_fp32.backward()
    grad_finite_fp32 = all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in trainable_params)
    optimizer.zero_grad(set_to_none=True)

    # Kiểm tra trích xuất đặc trưng FP32 & chuẩn L2
    model.eval()
    with torch.inference_mode():
        emb = model.extract_features(x[:2].float(), l2_normalize=True)
        norms = torch.linalg.norm(emb, dim=-1).cpu().numpy()
        emb_finite = bool(torch.isfinite(emb).all().item())
        emb_dim = int(emb.shape[1])
        l2_max_err = float(np.max(np.abs(norms - 1.0)))

    total_m = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_m = sum(p.numel() for p in trainable_params) / 1e6

    del model, optimizer, scaler, x, y, trainable_params
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "micro_batch": micro_bs,
        "accum_steps": accum_steps,
        "effective_bs": eff_bs,
        "grad_checkpointing": grad_ckpt,
        "total_params_M": round(total_m, 3),
        "trainable_params_M": round(trainable_m, 3),
        "embed_dim": emb_dim,
        "peak_vram_GB": round(peak_vram_gb, 3),
        "step_ms": round(elapsed_ms, 2),
        "loss_finite": all(np.isfinite(losses)),
        "grad_finite_fp32": grad_finite_fp32,
        "emb_finite": emb_finite,
        "l2_max_err": l2_max_err,
        "safe_under_6gb": peak_vram_gb < 5.5,
    }


def main() -> None:
    seed_everything(42)
    cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("outputs/thesis_experiments/modern_encoder_comparison")
    out_dir.mkdir(parents=True, exist_ok=True)

    env_info = {
        "git_commit": get_git_commit(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0,
        "timm": timm.__version__,
        "faiss": faiss.__version__,
        "huggingface_hub": huggingface_hub.__version__,
    }

    models_meta = {}
    for model_id, spec in MODERN_CONVNEXT_REGISTRY.items():
        timm_id = str(spec["timm_id"])
        pcfg = timm.get_pretrained_cfg(timm_id)
        models_meta[model_id] = {
            "timm_id": timm_id,
            "hf_hub_id": getattr(pcfg, "hf_hub_id", None),
            "license": getattr(pcfg, "license", None),
            "input_size": list(getattr(pcfg, "input_size", (3, 224, 224))),
            "interpolation": getattr(pcfg, "interpolation", None),
            "crop_pct": getattr(pcfg, "crop_pct", None),
            "mean": list(getattr(pcfg, "mean", ())),
            "std": list(getattr(pcfg, "std", ())),
            "expected_embed_dim": int(spec["embed_dim"]),
        }

    benchmarks = []
    configs_to_test = [
        ("convnext_tiny", 16, False),
        ("convnextv2_tiny", 16, False),
        ("convnextv2_tiny", 8, False),
        ("convnext_tiny_dinov3", 16, False),
        ("convnext_tiny_dinov3", 8, False),
    ]
    for model_name, bs, gc in configs_to_test:
        print(f"[VRAM] Testing {model_name} | micro_bs={bs} x {32//bs} = 32 | grad_ckpt={gc}...", flush=True)
        res = benchmark_finetune(model_name, cfg, micro_bs=bs, grad_ckpt=gc, device=device)
        benchmarks.append(res)
        print(
            f"  -> peak_vram={res['peak_vram_GB']:.3f} GB | step={res['step_ms']:.1f} ms | "
            f"params={res['total_params_M']:.2f}M | dim={res['embed_dim']} | "
            f"grad_finite_fp32={res['grad_finite_fp32']} | l2_err={res['l2_max_err']:.2e}",
            flush=True,
        )

    csv_path = out_dir / "vram_benchmark.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(benchmarks[0].keys()))
        writer.writeheader()
        writer.writerows(benchmarks)

    payload = {
        "environment": env_info,
        "models_metadata": models_meta,
        "vram_benchmarks": benchmarks,
    }
    json_path = out_dir / "smoke_compatibility.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã lưu kết quả tương thích & VRAM tại:\n - {csv_path}\n - {json_path}", flush=True)


if __name__ == "__main__":
    main()

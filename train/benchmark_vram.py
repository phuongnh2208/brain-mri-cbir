import csv
import json
from pathlib import Path
import time
import torch
import torch.nn as nn
import timm
import segmentation_models_pytorch as smp
import open_clip
from peft import LoraConfig, get_peft_model


def measure_step(name: str, model: nn.Module, batch_size: int, is_seg: bool = False) -> dict[str, object]:
    """Chạy nháp 3 bước forward+backward trên ảnh giả 224x224 để đo VRAM đỉnh (GB)."""
    device = torch.device("cuda")
    model = model.to(device).train()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")

    # Tạo ảnh giả (batch_size, 3 kênh màu, cao 224, rộng 224) và nhãn giả
    x = torch.randn(batch_size, 3, 224, 224, device=device)
    y = (
        torch.randint(0, 2, (batch_size, 1, 224, 224), device=device).float()
        if is_seg
        else torch.randint(0, 3, (batch_size,), device=device)
    )
    criterion = nn.BCEWithLogitsLoss() if is_seg else nn.CrossEntropyLoss()

    # Xóa bộ nhớ đệm và đặt lại đồng hồ đo đỉnh VRAM về 0
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = model(x)
            if isinstance(out, dict):
                out = out["logits"]
        if is_seg:
            with torch.amp.autocast("cuda", enabled=False):
                loss = criterion(out.float(), y.float())
        else:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = criterion(out, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) / 3 * 1000
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    total_m = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_m = sum(p.numel() for p in trainable_params) / 1e6
    grad_ok = all(p.grad is not None for p in trainable_params)
    assert grad_ok, f"Lỗi mất gradient ở một số tham số của {name}!"

    # Giải phóng mô hình khỏi GPU trước khi đo mô hình tiếp theo
    del model, optimizer, scaler, x, y, trainable_params
    torch.cuda.empty_cache()

    return {
        "name": name,
        "bs": batch_size,
        "accum_steps": 32 // batch_size,
        "effective_bs": 32,
        "total_M": round(total_m, 2),
        "trainable_M": round(trainable_m, 2),
        "peak_vram_GB": round(peak_gb, 2),
        "step_ms": round(elapsed_ms, 1),
        "grad_ok": grad_ok,
    }


def main() -> None:
    assert torch.cuda.is_available(), "Máy chưa nhận GPU CUDA!"
    print(f"Đang kiểm tra trên GPU: {torch.cuda.get_device_name(0)}\n")
    results = []

    # --- NHÓM 1: MÔ HÌNH PHÂN LỚP (Tác vụ A) ---
    print("1/8 Đang đo ResNet-50 (Phân lớp)...")
    results.append(measure_step("Cls | ResNet-50 (Full FT)", timm.create_model("resnet50", pretrained=False, num_classes=3), batch_size=16))

    print("2/8 Đang đo ConvNeXt-Tiny (Phân lớp)...")
    results.append(measure_step("Cls | ConvNeXt-Tiny (Full FT)", timm.create_model("convnext_tiny", pretrained=False, num_classes=3), batch_size=16))

    print("3/8 Đang đo Swin-Tiny (Phân lớp)...")
    results.append(measure_step("Cls | Swin-Tiny (Full FT)", timm.create_model("swin_tiny_patch4_window7_224", pretrained=False, num_classes=3), batch_size=16))

    print("4/8 Đang đo DINOv2 ViT-S/14 + LoRA + GC...")
    dino = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=False, img_size=224, num_classes=3)
    dino.set_grad_checkpointing(True)
    # LoRA + checkpointing: ép đầu ra patch_embed có requires_grad để gradient chảy qua khối đầu tiên
    dino.patch_embed.register_forward_hook(lambda m, i, o: o.requires_grad_(True))
    dino = get_peft_model(dino, LoraConfig(r=8, lora_alpha=16, target_modules=["qkv", "proj"], modules_to_save=["head"]))
    results.append(measure_step("Cls | DINOv2 ViT-S/14 (LoRA+GC)", dino, batch_size=8))

    print("5/8 Đang đo BiomedCLIP ViT-B/16 + LoRA + GC (lần đầu sẽ tải ~350MB cấu hình)...")
    clip_model, _ = open_clip.create_model_from_pretrained("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    visual = clip_model.visual
    del clip_model
    visual.set_grad_checkpointing(True)
    visual.trunk.patch_embed.register_forward_hook(lambda m, i, o: o.requires_grad_(True))
    # trunk là timm ViT: lớp thật tên qkv/proj (không có c_fc/c_proj)
    visual = get_peft_model(visual, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1, target_modules=["qkv", "proj"]))
    # visual ra vector 512 chiều -> cần head 3 lớp để CrossEntropy đúng bài toán phân lớp
    clip_cls = nn.Sequential(visual, nn.Linear(512, 3))
    results.append(measure_step("Cls | BiomedCLIP ViT-B/16 (LoRA+GC)", clip_cls, batch_size=8))

    # --- NHÓM 2: MÔ HÌNH PHÂN ĐOẠN (Tác vụ B) ---
    print("6/8 Đang đo ResNet-50 + U-Net (Phân đoạn)...")
    results.append(measure_step("Seg | ResNet-50 + U-Net", smp.Unet("resnet50", encoder_weights=None, classes=1), batch_size=16, is_seg=True))

    print("7/8 Đang đo ConvNeXt-Tiny + UPerNet (Phân đoạn)...")
    seg_cn = smp.UPerNet("tu-convnext_tiny", encoder_weights=None, classes=1)
    seg_cn.encoder.model.set_grad_checkpointing(True)
    results.append(measure_step("Seg | ConvNeXt-Tiny + UPerNet (GC)", seg_cn, batch_size=8, is_seg=True))

    print("8/8 Đang đo Swin-Tiny + UPerNet (Phân đoạn)...")
    seg_sw = smp.UPerNet("tu-swin_tiny_patch4_window7_224", encoder_weights=None, classes=1)
    seg_sw.encoder.model.set_grad_checkpointing(True)
    results.append(measure_step("Seg | Swin-Tiny + UPerNet (GC)", seg_sw, batch_size=8, is_seg=True))

    # --- IN BẢNG KẾT QUẢ & LƯU CSV/JSON ---
    print("\n" + "=" * 94)
    print(f"{'Mô hình':<36} | {'BS':>6} | {'Total(M)':>8} | {'Train(M)':>8} | {'VRAM(GB)':>8} | {'Step(ms)':>8}")
    print("-" * 94)
    for r in results:
        bs_str = f"{r['bs']}x{r['accum_steps']}"
        print(f"{r['name']:<36} | {bs_str:>6} | {r['total_M']:>8.2f} | {r['trainable_M']:>8.2f} | {r['peak_vram_GB']:>8.2f} | {r['step_ms']:>8.1f}")
    print("=" * 94)

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "vram_benchmark.csv"
    json_path = out_dir / "vram_benchmark.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    payload = {
        "gpu_name": torch.cuda.get_device_name(0),
        "total_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2),
        "torch_version": torch.__version__,
        "image_size": "224x224",
        "results": results,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nĐã lưu kết quả benchmark tại:\n - {csv_path}\n - {json_path}")


if __name__ == "__main__":
    main()
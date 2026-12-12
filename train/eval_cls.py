"""Đánh giá lại độc lập 1 checkpoint Tác vụ A trên split chuẩn theo PID (val + test) và xuất dự đoán từng ảnh.

Dùng để (1) kiểm chứng số liệu trong summary.json của lượt chạy, (2) cấp predictions.csv cho XAI / kiểm định thống kê.
Chỉ hỗ trợ split chuẩn (patient_disjoint_split). Không chọn/ tinh chỉnh gì theo test.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.dataset import build_dataloaders  # noqa: E402
from models.classifiers import build_classifier  # noqa: E402
from train.metrics_cls import evaluate_classification  # noqa: E402


@torch.inference_mode()
def predict(model: nn.Module, loader, device: torch.device) -> pd.DataFrame:
    model.eval()
    rows = []
    for batch in loader:
        x = batch["image"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            logits = model(x)
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        for i in range(len(probs)):
            rows.append({"image_id": batch["image_id"][i], "pid": batch["pid"][i], "label": int(batch["label"][i]),
                         **{f"p{c}": float(probs[i, c]) for c in range(probs.shape[1])}})
    df = pd.DataFrame(rows)
    pc = [c for c in df.columns if c.startswith("p") and c[1:].isdigit()]
    df["pred"] = df[pc].to_numpy().argmax(1)
    df["conf"] = df[pc].to_numpy().max(1)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    run_dir = Path(a.run_dir)
    cfg = yaml.safe_load((run_dir / "config_snapshot.yaml").read_text(encoding="utf-8"))
    summ = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summ["split_info"]["split_mode"] == "patient_disjoint_split", "Chỉ hỗ trợ split chuẩn theo PID"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(run_dir / "best_model.pt", map_location=device, weights_only=False)
    model = build_classifier(ckpt["model_name"], ckpt["num_classes"], cfg, pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    mcfg = cfg["models"][ckpt["model_name"]]["cls"]
    _, val_loader, test_loader, info = build_dataloaders(
        cfg, source="figshare", split_col="split", norm_mode=model.norm_mode,
        batch_size=int(mcfg["micro_batch"]), task="cls", seed=int(summ["seed"]), num_workers=a.workers)
    names = ckpt["class_names"]
    out = {"run_dir": run_dir.as_posix(), "checkpoint_epoch": ckpt["epoch"], "split_info": {k: v for k, v in info.items() if k != "train_labels"}}
    for tag, loader in (("val", val_loader), ("test", test_loader)):
        df = predict(model, loader, device)
        df.to_csv(run_dir / f"predictions_{tag}.csv", index=False)
        pc = [f"p{c}" for c in range(len(names))]
        m = evaluate_classification(df[pc].to_numpy(), df["label"].to_numpy(), names)
        m.pop("_calibration_bins")
        out[f"{tag}_metrics"] = m
        ref = summ[f"{tag}_metrics"]
        out[f"{tag}_matches_summary"] = {k: bool(abs(m[k] - ref[k]) < 1e-3) for k in ("accuracy", "macro_f1", "ece")}
    (run_dir / "reeval.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("checkpoint_epoch", "val_matches_summary", "test_matches_summary")}, indent=1))
    t = out["test_metrics"]
    print(f"TEST acc={t['accuracy']} macroF1={t['macro_f1']} ece={t['ece']} cm={t['confusion_matrix']}")


if __name__ == "__main__":
    main()

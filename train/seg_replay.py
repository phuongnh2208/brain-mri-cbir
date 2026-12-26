"""Replay the original FP32 export in manifest order and record exact per-image evidence."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import yaml

from data.dataset import BrainMRIDataset, get_transforms
from data.binary_mask import read_png
from models.segmenters import build_segmenter
from train.seg_provenance import resolve_run
from train.train_seg import load_figshare_seg_splits


@torch.inference_mode()
def replay(run, out, smoke=False):
    default = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf8"))
    path = run / "best_model.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    cfg, threshold, sha, config_id, summary = resolve_run(path, checkpoint, default)
    tr, va, info = load_figshare_seg_splits(default, cfg, verify_all_masks=False)
    if info["manifest_sha256"] != summary["manifest_sha256"]:
        raise ValueError("Replay manifest mismatch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = build_segmenter(cfg["model"]["name"], cfg, pretrained=False).eval().to(device)
    net.load_state_dict(checkpoint["state_dict"], strict=True)
    rows, scores = [], []
    for split, frame in [("train", tr), ("val", va)]:
        if smoke:
            frame = frame.groupby("class_label").head(2)
        loader = DataLoader(BrainMRIDataset(frame, get_transforms(default, False), "seg"), batch_size=16)
        for batch in loader:
            prob = torch.sigmoid(net(batch["image"].to(device))).cpu().numpy()[:, 0]
            for image_id, arr in zip(batch["image_id"], prob, strict=True):
                stem = run / "predictions" / split
                stored = read_png(stem / "probs_orig_u16" / (image_id + ".png"))
                pred = cv2.resize(arr, stored.shape[::-1], interpolation=cv2.INTER_LINEAR)
                if not np.isfinite(pred).all() or pred.min() < 0 or pred.max() > 1:
                    raise ValueError(f"Invalid replay: {image_id}")
                encoded = np.rint(pred * 65535).astype(np.uint16)
                delta = np.abs(encoded.astype(int) - stored)
                saved_mask = read_png(stem / "masks_orig" / (image_id + ".png")) != 0
                rows.append(dict(image_id=image_id, split=split, differing_u16=int(np.count_nonzero(delta)),
                                 max_u16=int(delta.max()), differing_mask=int(np.count_nonzero(saved_mask != (pred >= threshold)))))
                if split == "val":
                    gt = read_png(Path(frame.loc[frame.image_id.eq(image_id), "mask_path"].item())) != 0
                    for t in (.35,.40,.45,.50,.55,.60,.65):
                        mask = pred >= t
                        disagree = (stored.astype(np.float64) >= t*65535) != mask
                        bad = disagree & (np.abs(stored.astype(np.float64) - t*65535) > .5)
                        tp = (mask & gt).sum()
                        scores.append(dict(image_id=image_id, threshold=t, dice=2*tp/(gt.sum()+mask.sum()),
                                           iou=tp/(mask|gt).sum(), pred_empty=not mask.any(),
                                           png_differing_pixels=int(disagree.sum()), unexplained_pixels=int(bad.sum())))
    table = pd.DataFrame(rows)
    table.to_csv(out / "checkpoint_replay_images.csv", index=False)
    pd.DataFrame(scores).to_csv(out / "checkpoint_replay_sweep.csv", index=False)
    result = dict(images=len(rows), mode="smoke" if smoke else "full", device=str(device), precision="float32",
                  checkpoint_sha256=sha, config_fingerprint=config_id, manifest_sha256=info["manifest_sha256"],
                  threshold=threshold, batch_size=16, torch_version=str(torch.__version__),
                  cudnn_deterministic=torch.backends.cudnn.deterministic,
                  unexplained_grid_pixels=sum(x["unexplained_pixels"] for x in scores), max_u16=int(table.max_u16.max()), differing_u16=int(table.differing_u16.sum()),
                  differing_mask=int(table.differing_mask.sum()), epoch=checkpoint["epoch"])
    (out / "checkpoint_replay.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    root = Path("outputs/thesis_experiments/04_5_segmentation")
    print(replay(root / "resnet50_unet", root / "4.5.1-integrity-v1"))


"""Bind segmentation inference to its training run."""
import hashlib
import json
from pathlib import Path
import subprocess

import yaml


LEGACY_SHA = "ffbd5e8bac0910be554547acc435fbc87288e61d3f9e59b0f248f0b568234810"


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def resolve_run(path, checkpoint, default, threshold=None):
    summary = json.loads((path.parent / "summary.json").read_text(encoding="utf8"))
    snapshot = yaml.safe_load((path.parent / "config_snapshot.yaml").read_text(encoding="utf8"))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != summary["checkpoint_sha256"]:
        raise ValueError("Checkpoint SHA-256 mismatch")
    architecture = (snapshot["model"]["name"], snapshot["model"]["encoder_name"], "unet")
    for source in (checkpoint, summary):
        if tuple(source[k] for k in ("model_name", "encoder_name", "decoder_name")) != architecture:
            raise ValueError("Checkpoint architecture mismatch")
    if "epoch" in checkpoint and checkpoint["epoch"] != summary["best_epoch"]:
        raise ValueError("Checkpoint epoch mismatch")
    if snapshot["model"]["classes"] != 1 or snapshot["model"]["in_channels"] != 3 or snapshot["model"]["activation"] is not None:
        raise ValueError("Invalid binary segmentation architecture")
    if digest == LEGACY_SHA:
        if hashlib.sha256((path.parent / "config_snapshot.yaml").read_bytes()).hexdigest() != "14bf630934f67bebb72f9c953240682956b57f30b59fbd2adf9a6ab2aed7c4fc" or summary["selected_threshold"] != .35:
            raise ValueError("Legacy snapshot or threshold mismatch")
        blob = subprocess.check_output(["git", "show", "6b1de9a:configs/default.yaml"])
        preprocess = yaml.safe_load(blob)["preprocess"]
    else:
        preprocess = checkpoint["preprocess"]
        if preprocess != snapshot["preprocess"] or fingerprint(snapshot) != checkpoint["config_fingerprint"]:
            raise ValueError("Training config fingerprint mismatch")
    if preprocess != default["preprocess"] or preprocess["image_size"] != snapshot["data"]["image_size"]:
        raise ValueError("Preprocessing fingerprint mismatch")
    selected = summary["selected_threshold"]
    if not 0 <= selected <= 1 or threshold not in (None, selected):
        raise ValueError("Threshold does not match checkpoint summary")
    return snapshot, selected, digest, fingerprint({**snapshot, "preprocess": preprocess}), summary


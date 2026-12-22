"""Verify the frozen protocol against the checked-in lock before any data access."""
import hashlib
import json
from pathlib import Path

import yaml

CFG = Path("configs/morphology.yaml")
DOCS = Path("docs/experiments/04_4_morphology")
LOCK = Path("configs/morphology_lock.json")
MODELS = ["resnet50","convnext_tiny","swin_tiny","dinov2_vits14","biomedclip_vitb16"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(cfg):
    if cfg != yaml.safe_load(CFG.read_text(encoding="utf8")):
        raise ValueError("In-memory configuration differs from protocol")
    models=yaml.safe_load(Path("configs/retrieval.yaml").read_text(encoding="utf8"))["models"]
    if models != MODELS:
        raise ValueError("Expected all five registered encoders")
    return dict(version=cfg["version"], config_sha256=sha(CFG),
                decisions_sha256=sha(DOCS/"STAGE4_4_DECISIONS.md"),protocol_sha256=sha(DOCS/"STAGE4_4_PROTOCOL.md"),
                seed=cfg["seed"],bootstrap_repeats=cfg["bootstrap_repeats"],random_repeats=cfg["random_repeats"],
                encoders=models,endpoint="main/continuous/image/within_class/mean_query_ndcg10",
                selection="Report the Pareto frontier and all leaders on each axis (semantic mAP, morphology nDCG@10); no composite score, Test selection or single fusion encoder.")


def verify_lock(cfg):
    current=snapshot(cfg)
    if current != json.loads(LOCK.read_text(encoding="utf8")):
        raise ValueError("Protocol lock mismatch")
    return current


def result_dir(cfg,smoke):
    return Path(cfg["output"])/cfg["version"]/("train_smoke" if smoke else "validation")

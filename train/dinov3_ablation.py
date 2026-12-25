"""Run the two Figshare validation arms from the D0 configuration."""
import hashlib
import json
from pathlib import Path

import torch
import yaml

from data.dataset import build_dataloaders
from models.classifiers import DINOV3_ABLATIONS, build_classifier
from train.train_cls import build_warmup_cosine_scheduler, dinov3_optimizer, train_single_run
from train.utils import compute_class_weights, seed_everything

ROOT = Path("outputs/dinov3_ablation")
BASE = "convnext_tiny_dinov3"


def preflight(cfg, name):
    seed_everything(42)
    model = build_classifier(name, 3, cfg).cuda().train()
    train, _, _, info = build_dataloaders(cfg, num_workers=0)
    assert (info["train_samples"], info["val_samples"]) == (2151, 458)
    weights = compute_class_weights(info["train_labels"], num_classes=3, device=torch.device("cuda"))
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg["train"]["label_smoothing"])
    opt = dinov3_optimizer(model, cfg["models"][name]["cls"]["lr"], cfg["train"]["optimizer"]["weight_decay"])
    build_warmup_cosine_scheduler(opt, 50, 5)
    net = model.backbone
    body, head = opt.param_groups
    expected = set(net.stages[3].parameters()) if name.endswith("d2") else set(net.parameters()) - set(net.head.parameters())
    assert set(body["params"]) == expected
    assert set(head["params"]) == set(net.head.parameters())
    active = body["params"] + head["params"]
    assert len(active) == len(set(active))
    assert set(active) == {p for p in net.parameters() if p.requires_grad}
    before = {p: p.detach().clone() for p in net.parameters()}
    scaler = torch.amp.GradScaler("cuda")
    batches = iter(train)
    for attempt in range(1, 17):
        opt.zero_grad(set_to_none=True)
        for _ in range(2):
            batch = next(batches)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = loss_fn(model(batch["image"].cuda()), batch["label"].cuda()) / 2
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(active, cfg["train"]["grad_clip_norm"])
        scaler.step(opt)
        scaler.update()
        if opt.state:
            break
    assert torch.isfinite(norm) and all(opt.state[p]["step"] == 1 for p in active)
    frozen = set(before) - set(active)
    assert all(p.grad is None and torch.equal(p, before[p]) for p in frozen)
    report = dict(attempts=attempt, frozen=sum(p.numel() for p in frozen), steps=1)
    for group in opt.param_groups:
        params = group["params"]
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        assert any(not torch.equal(p, before[p]) for p in params)
        grad = sum(p.grad.float().square().sum() for p in params).sqrt().item()
        assert grad > 0
        report[group["name"]] = dict(count=sum(p.numel() for p in params), lr=group["initial_lr"],
                                     warmup_lr=group["lr"], grad_norm=grad)
    print(name, report, flush=True)
    return report


def main():
    retrieval = yaml.safe_load(Path("configs/retrieval_modern.yaml").read_text(encoding="utf8"))
    d0 = Path(retrieval["checkpoints"][BASE + "_ft"])
    cfg = yaml.safe_load((d0.parent / "config_snapshot.yaml").read_text(encoding="utf8"))
    ref = Path(retrieval["output"]) / "val" / (BASE + "_ft") / "run.json"
    provenance = json.loads(ref.read_text())
    assert Path(provenance["source"]) == d0 and d0.is_file()
    assert hashlib.sha256(Path(cfg["paths"]["manifest"]).read_bytes()).hexdigest() == provenance["manifest_sha256"]
    assert cfg["train"]["epochs"] == 50 and cfg["train"]["scheduler"]["warmup_epochs"] == 5
    cfg["paths"]["outputs_dir"] = ROOT.as_posix()
    checks = {}
    for name, lr in DINOV3_ABLATIONS.items():
        cfg["models"][name] = {**cfg["models"][BASE], "backbone_lr": lr}
        checks[name] = preflight(cfg, name)
    ROOT.mkdir(parents=True, exist_ok=False)
    (ROOT / "checks.json").write_text(json.dumps(checks, indent=2))
    for name in DINOV3_ABLATIONS:
        train_single_run(cfg, name, seed=42, evaluate_test=False)


if __name__ == "__main__":
    main()

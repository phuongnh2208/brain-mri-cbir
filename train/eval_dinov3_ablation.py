"""Figshare validation only. Reuse the three reference runs and audit both retrieval axes."""
import json
from pathlib import Path

import pandas as pd
import torch
import yaml

from cbir.check_global import check
from cbir.check_morphology_modern import check_modern
from cbir.evaluate_global import read_config, run
from cbir.evaluate_morphology_modern import evaluate_modern
from cbir.extract import splits
from cbir.morphology_lock import CFG, sha, verify_lock
from train.dinov3_ablation import BASE, DINOV3_ABLATIONS, ROOT


def main():
    lock = verify_lock(read_config(CFG))
    cfg = read_config("configs/default.yaml")
    rc = read_config("configs/retrieval_modern.yaml")
    morph = read_config("configs/morphology_modern.yaml")
    for field in ("seed", "random_repeats", "bootstrap_repeats"):
        assert morph[field] == lock[field]
    manifest = Path(cfg["paths"]["manifest"])
    g, q = splits(manifest, "val")
    folders = {key: morph["encoders"][key] for key in ("convnext_tiny", "convnextv2_tiny_ft", BASE + "_ft")}
    global_dir = ROOT / "global" / "val"
    for name in DINOV3_ABLATIONS:
        checkpoint, = (ROOT / "cls").glob(f"{name}_*/best_model.pt")
        assert (checkpoint.parent / "summary.json").exists()
        rc["checkpoints"][name] = checkpoint.as_posix()
        folder = global_dir / name
        folders[name] = folder.as_posix()
        if not (folder / "summary.csv").exists():
            run(name, folder, g, q, cfg, rc, torch.device("cuda"))
            torch.cuda.empty_cache()
    combined = global_dir / "summary.csv"
    if not combined.exists():
        pd.concat([pd.read_csv(global_dir / name / "summary.csv") for name in DINOV3_ABLATIONS]).to_csv(
            combined, index=False)
    rows = []
    for name, folder in folders.items():
        path = Path(folder)
        provenance = json.loads((path / "run.json").read_text(encoding="utf8"))
        assert provenance["manifest_sha256"] == sha(manifest)
        checkpoint = Path(provenance["source"])
        if name in rc["checkpoints"]:
            assert checkpoint.resolve() == Path(rc["checkpoints"][name]).resolve()
        summary = json.loads((checkpoint.parent / "summary.json").read_text(encoding="utf8"))
        assert summary["seed"] == 42 and summary["split_info"]["split_mode"] == "patient_disjoint_split"
        check(path.parent, [name])
        scores = pd.read_csv(path / "summary.csv").set_index("mode")
        val = summary["val_metrics"]
        rows.append(dict(model=name, epoch=summary["best_epoch"], accuracy=val["accuracy"],
                         macro_f1=val["macro_f1"], ece=val["ece"], precision1=scores.loc["image", "P@1"],
                         mAP=scores.loc["image", "mAP"], diverse_mAP=scores.loc["patient_diverse", "mAP"]))
    morph.update(encoders=folders, output=(ROOT / "morphology").as_posix())
    out = Path(morph["output"]) / morph["version"] / "validation"
    if not out.exists():
        (ROOT / "morphology.yaml").write_text(yaml.safe_dump(morph), encoding="utf8")
        evaluate_modern(morph, list(folders), False, out)
    check_modern(out, morph)
    metrics = pd.read_csv(out / "summary.csv").query("variant == 'main' and gain == 'continuous'")
    table = pd.DataFrame(rows).set_index("model")
    for mode in ("image", "patient_diverse"):
        subset = metrics[metrics["mode"] == mode].set_index("model")
        table[mode + "_ndcg10"] = subset["ndcg10"]
    assert table.notna().all().all()
    print(table.round(5).to_string())
    table.to_csv(ROOT / "validation.csv", mode="x")


if __name__ == "__main__":
    main()

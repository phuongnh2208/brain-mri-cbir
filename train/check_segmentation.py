"""Independent Figshare segmentation artifact audit. Run as python -m train.check_segmentation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import entr
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from data.dedup_utils import crop_black_border, sha256_pixels

ROOT = Path("outputs/thesis_experiments/04_5_segmentation")
MANIFEST = Path("data/processed/master_manifest.csv")
MANIFEST_SHA = "202ce6468793a998d39d3a9401cb6ddef7000c5033cadf3e1ecf5457845314f2"
PID = "patient_or_cluster_id"
HALF = 0.5 / 65535
COHORTS = (("train",2151,162),("val",458,34))
GRID = (.35, .40, .45, .50, .55, .60, .65)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def png(path):
    data = path.read_bytes()
    require(data.startswith(b"\x89PNG\r\n\x1a\n"), f"Invalid PNG: {path}")
    a = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    require(a is not None and a.ndim == 2, f"Invalid grayscale image: {path}")
    return a


def consistency(u, mask, threshold):
    require(u.dtype == np.uint16 and u.shape == mask.shape, "Probability bit depth or shape")
    p = u.astype(np.float64) / 65535
    different = (p >= threshold) != mask
    unexplained = different & (np.abs(p - threshold) > HALF)
    return p, int(different.sum()), int(unexplained.sum())


def overlap(mask, gt):
    common = np.count_nonzero(mask & gt)
    total = int(mask.sum() + gt.sum())
    return (2 * common / total, common / (total - common)) if total else (1., 1.)


def hd(mask, gt):
    if not mask.any() or not gt.any():
        return np.nan if mask.any() != gt.any() else 0.
    def surface(a):
        eroded = cv2.erode(a.astype(np.uint8), np.ones((3, 3), np.uint8),
                           borderType=cv2.BORDER_CONSTANT, borderValue=0)
        return np.argwhere(a != eroded)
    a, b = surface(mask), surface(gt)
    return np.percentile(np.r_[cKDTree(a).query(b)[0], cKDTree(b).query(a)[0]], 95)


def splits(frame):
    tr, va = (frame[frame.split.eq(s)] for s in ("train", "val"))
    for field in ("image_id", PID, "h_pix"):
        require(not set(tr[field]).intersection(va[field]), f"Train/Val overlap: {field}")
    require(not frame.image_id.duplicated().any(), "Duplicate manifest ID")


def compare(checks, scope, key, name, old, new, tol=0.):
    if isinstance(new, (str, bool, np.bool_)):
        ok = old == new
    else:
        ok = np.isclose(old, new, atol=tol, rtol=0, equal_nan=True)
    checks.append(dict(scope=scope, key=key, metric=name, stored=old, recomputed=new,
                       tolerance=tol, passed=bool(ok)))


def compare_table(checks, run, file, table, key, smoke=False):
    old = pd.read_csv(run / file).set_index(key)
    require(old.index.is_unique, f"Duplicate key: {file}")
    new = table.set_index(key)
    if not smoke:
        require(set(old.index) == set(new.index), f"Key coverage: {file}")
    require(set(new.columns) <= set(old.columns), f"Missing fields: {file}")
    for idx, row in new.iterrows():
        for col, value in row.items():
            compare(checks, file, idx, col, old.at[idx, col], value, 1e-12)


def audit(run, out, smoke=False, replay_scores=None):
    require(digest(MANIFEST) == MANIFEST_SHA, "Manifest SHA mismatch")
    frame = pd.read_csv(MANIFEST)
    frame = frame[frame.source_dataset.eq("figshare") & frame.split.isin(["train","val"])].sort_values("image_id")
    splits(frame)
    default = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf8"))
    size = default["preprocess"]["image_size"]
    cfg = yaml.safe_load((run / "config_snapshot.yaml").read_text(encoding="utf8"))
    require(size == cfg["data"]["image_size"], "Input size")
    summary = json.loads((run / "summary.json").read_text(encoding="utf8"))
    pred = run / "predictions"
    exp = json.loads((pred / "export_summary.json").read_text(encoding="utf8"))
    sha = digest(run / "best_model.pt")
    require(exp["test_locked"] is True and summary["test_locked"] is True and exp["train_in_sample"] is True and exp["val_in_sample"] is False, "Invalid split policy")
    threshold = summary["selected_threshold"]
    require(threshold == exp["segmentation_threshold"] == .35, "Threshold mismatch")
    require(sha == summary["checkpoint_sha256"] == exp["checkpoint_sha256"], "Checkpoint SHA mismatch")
    require(exp["manifest_sha256"] == summary["manifest_sha256"] == MANIFEST_SHA, "Metadata manifest")
    require(Path(exp["checkpoint"]).resolve() == (run / "best_model.pt").resolve(), "Checkpoint path")
    expected_top = {"train","val","export_summary.json","val_predictions.csv","train_predictions_insample.csv"}
    require({x.name for x in pred.iterdir()} == expected_top, "Unexpected cache entries")
    artifacts, alignment, pixels, areas, metrics, checks, points = [], [], [], [], [], [], []
    for split, n, patients in COHORTS:
        cohort = frame[frame.split.eq(split)]
        require(len(cohort) == n and cohort[PID].nunique() == patients, f"{split} count")
        name = "train_predictions_insample.csv" if split == "train" else "val_predictions.csv"
        meta = pd.read_csv(pred / name)
        require(meta.image_id.tolist() == cohort.image_id.tolist(), f"{split} ID order")
        for field in (PID,"class_label","split"):
            require(meta[field].tolist() == cohort[field].tolist(), f"{split} {field}")
        require(meta.in_sample.eq(split == "train").all() and meta.segmentation_threshold.eq(threshold).all()
                and meta.checkpoint_sha256.eq(sha).all(), f"{split} export provenance")
        require({p.name for p in (pred/split).iterdir()} == {"masks_orig","probs_orig_u16"}, "Cache directories")
        for folder in ("masks_orig","probs_orig_u16"):
            require({p.name for p in (pred/split/folder).iterdir()} == {i+".png" for i in meta.image_id}, "Cache coverage")
        meta = meta.set_index("image_id")
        for r in (cohort.groupby("class_label").head(2) if smoke else cohort).itertuples():
            key = r.image_id
            m = meta.loc[key]
            ctx = dict(image_id=key, patient_or_cluster_id=getattr(r, PID), class_label=r.class_label)
            paths = [pred/split/folder/(key+".png") for folder in ("masks_orig","probs_orig_u16")]
            require(all(Path(v).resolve() == path.resolve() for v,path in zip(
                [m.pred_mask_path,m.pred_prob_u16_path],paths)), f"{key}: path/split")
            image, raw, binary, u = map(png, [Path(r.image_path),Path(r.mask_path),*paths])
            require(sha256_pixels(crop_black_border(image)) == r.h_pix, f"{key}: MRI pixel hash")
            require(raw.shape == image.shape == binary.shape == (m.orig_height,m.orig_width)
                    and m.model_input_size == size, f"{key}: geometry")
            require(m.coord_system == "original_image_coords_via_bilinear_prob_resize", f"{key}: coordinates")
            peak = raw.max()
            require(peak in (0,1,255) and ((raw == 0)|(raw == peak)).all(), f"{key}: GT encoding")
            require(binary.dtype == np.uint8 and ((binary == 0)|(binary == 255)).all(), f"{key}: export encoding")
            gt, mask = raw != 0, binary != 0
            p, count, bad = consistency(u,mask,threshold)
            small = cv2.resize(gt.astype(np.uint8),(size,size),interpolation=cv2.INTER_NEAREST)
            areas.append(dict(**ctx,split=split,encoding_peak=int(peak),original_area=int(gt.sum()),resized_area=int(small.sum())))
            area, empty = mask.mean(), not mask.any()
            # Entropy is uniformly continuous with modulus H(delta); CSV rounds to 6 decimals.
            bounded = np.clip(p,1e-7,1-1e-7)
            entropy = (entr(bounded)+entr(1-bounded)).mean()
            cc = cv2.connectedComponents(mask.astype(np.uint8),connectivity=8)[0]-1
            for col,value,tol in [("empty_mask_flag",empty,0),("connected_component_count",cc,0),
                                  ("mask_area_ratio",round(float(area),6),0.),("mean_foreground_prob",p[mask].mean() if not empty else 0.,HALF+5e-7+2e-7),
                                  ("prediction_entropy",entropy,entr(HALF)+entr(1-HALF)+5e-7)]:
                compare(checks,"prediction metadata",key,col,m[col],value,tol)
            alignment.append(dict(**ctx,split=split,in_sample=m.in_sample,mask_path=str(paths[0]),prob_path=str(paths[1])))
            artifacts.append(dict(image_id=key,split=split,mask_sha256=digest(paths[0]),prob_sha256=digest(paths[1]),
                                  height=image.shape[0],width=image.shape[1],empty=empty,tiny=0 < area < default["cbir"]["roi"]["min_area_ratio"]))
            pixels.append(dict(image_id=key,pixels=u.size,different=count,quantized=count-bad,unexplained=bad))
            if split == "val":
                d,j = overlap(mask,gt)
                metrics.append(dict(**ctx,dice=d,iou=j,hd95_px=hd(mask,gt),gt_area_ratio=gt.mean(),
                                    pred_area_ratio=area,gt_empty=not gt.any(),pred_empty=empty))
                for t in GRID:
                    b = mask if t == threshold else p >= t
                    d,j = overlap(b,gt)
                    points.append(dict(**ctx,threshold=t,dice=d,iou=j,pred_empty=not b.any(),
                                       hd95_px=hd(b,gt) if t == .5 else np.nan))
    for name,rows in [("artifact_integrity",artifacts),("prediction_alignment",alignment),
                      ("probability_mask_consistency",pixels),("small_tumor_resize_audit",areas)]:
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
    images = pd.DataFrame(metrics)
    images.to_csv(out/"recomputed_val_per_image.csv",index=False)
    compare_table(checks,run,"val_per_image.csv",images,"image_id",smoke)
    if not smoke:
        for key, suffix in [("class_label","class"),(PID,"pid")]:
            group = images.groupby(key)
            agg = group.agg(n_images=("dice","size"),dice_mean=("dice","mean"),iou_mean=("iou","mean"),
                            hd95_px_mean=("hd95_px","mean"),empty_pred_count=("pred_empty","sum"))
            if suffix == "class":
                agg = agg.assign(dice_std=group.dice.std(),iou_std=group.iou.std(),hd95_px_median=group.hd95_px.median())
            else:
                agg["class_label"] = group.class_label.first()
            agg = agg.reset_index()
            agg.to_csv(out/f"recomputed_val_per_{suffix}.csv",index=False)
            compare_table(checks,run,f"val_per_{suffix}.csv",agg,key)
        describe_cases(out,images,pd.DataFrame(areas))
        grid = pd.DataFrame(points)
        if replay_scores is not None:
            # PNGs lose the side of the threshold inside the rounding interval.
            # Use FP32 only after an exact checkpoint-to-cache replay.
            cols = ["image_id","threshold"]
            compared = grid.merge(replay_scores,on=cols,validate="one_to_one",suffixes=("_png",""))
            require(len(compared) == len(grid) == len(replay_scores), "Replay grid coverage")
            diff = (compared.dice - compared.dice_png).abs() > 1e-12
            compared[diff].to_csv(out/"sweep_quantization_images.csv",index=False)
            grid = compared
        statistics(run,out,images,grid,summary,checks)
        for split in ("train","val"):
            rows = [row for row in artifacts if row["split"] == split]
            compare(checks,"export",split,"empty_masks",exp[split+"_empty_masks"],sum(row["empty"] for row in rows))
            compare(checks,"export",split,"count",exp[split+"_count"],len(rows))
    cross = pd.DataFrame(checks)
    cross.to_csv(out/"metric_crosscheck.csv",index=False)
    cross[~cross.passed].to_csv(out/"findings.csv",index=False)
    result = dict(images=len(artifacts),validation=len(images),checkpoint_sha256=sha,manifest_sha256=MANIFEST_SHA,
                  metric_discrepancies=int((~cross.passed).sum()),**pd.DataFrame(pixels).sum(numeric_only=True).astype(int).to_dict())
    result["passed"] = result["metric_discrepancies"] == result["unexplained"] == 0
    (out/"audit_summary.json").write_text(json.dumps(result,indent=2))
    return result



def describe_cases(out, images, areas):
    by = images.groupby(PID)
    by.agg(images=("dice","size"),empty=("pred_empty","sum"),low_dice=("dice",lambda d: (d < .5).sum()),
           mean_dice=("dice","mean")).to_csv(out/"errors_by_pid.csv")
    for labels, name in [(["split"],"split"),(["split","class_label"],"class"),(["split",PID],"pid")]:
        groups = areas.groupby(labels)
        groups[["original_area","resized_area"]].describe().to_csv(out/f"resize_by_{name}.csv")
    area_stats = areas.groupby("split").agg(nonempty=("original_area",lambda a: (a > 0).sum()),
                                             empty_after_resize=("resized_area",lambda a: (a == 0).sum()))
    area_stats.to_csv(out/"resize_counts.csv")
    stats = images[["dice","iou","hd95_px"]].agg(["count","mean","median","std"])
    stats.to_csv(out/"distribution_validation.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7,4))
    for label, group in images.groupby("class_label"):
        ax.scatter(group.gt_area_ratio*100, group.dice, label=label, s=10, alpha=.6)
    ax.set(xlabel="GT area (% of original image)", ylabel="Dice", xscale="log")
    ax.legend()
    (out/"figures").mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(out/"figures"/"dice_by_gt_area.png",dpi=150)
    plt.close(fig)


def statistics(run,out,images,points,summary,checks):
    sweep = pd.read_csv(run/"threshold_sweep.csv").set_index("threshold")
    require(list(sweep.index) == list(GRID),"Threshold grid mismatch")
    for t, frame in points.groupby("threshold"):
        metrics = dict(n_images=len(frame),n_tumor_images=int((~images.gt_empty).sum()),n_pids=frame[PID].nunique(),
                       tumor_only_dice=frame.dice.mean(),tumor_only_iou=frame.iou.mean(),
                       tumor_only_dice_std=frame.dice.std(),tumor_only_iou_std=frame.iou.std(),
                       hd95_undefined_empty_pred=int(frame.pred_empty.sum()))
        for col,value in metrics.items():
            compare(checks,"threshold_sweep",t,col,sweep.at[t,col],value,5e-7)
        if t in (.35,.50):
            distances = images.hd95_px if t == .35 else frame.hd95_px
            metrics.update(threshold=t,hd95_px_mean=distances.mean(),hd95_px_median=distances.median())
            block = summary["val_metrics_at_"+("selected_threshold" if t == .35 else "default_050")+"_orig_coords"]
            for col,value in metrics.items():
                compare(checks,"summary",t,col,block[col],value,5e-5 if col.startswith("hd95_px") else 5e-7)
    for col in ("dice","iou"):
        name = "val_patient_macro_"+col
        compare(checks,"summary","val",name,summary[name],images.groupby(PID)[col].mean().mean(),5e-7)
    hist = pd.read_csv(run/"history.csv")
    best = hist.loc[hist.val_tumor_dice.idxmax()]
    for name,value in [("best_epoch",best.epoch),("epochs_ran",len(hist)),("best_val_tumor_dice_224_at_050",best.val_tumor_dice)]:
        compare(checks,"history","val",name,summary[name],value)
    empty = images[images.pred_empty]
    empty.to_csv(out/"empty_prediction_analysis.csv",index=False)
    images.nsmallest(25,"dice").to_csv(out/"lowest_dice.csv",index=False)
    ids = sorted(images[PID].unique())
    draws = np.random.default_rng(20261220).integers(0,len(ids),(10000,len(ids)))
    boot = {}
    for t in (.35,.50):
        grouped = points[points.threshold.eq(t)].groupby(PID)
        sizes = grouped.size().loc[ids].to_numpy()
        for col in ("dice","iou"):
            totals = grouped[col].sum().loc[ids].to_numpy()
            boot[t,col] = (totals.sum()/sizes.sum(),totals[draws].sum(1)/sizes[draws].sum(1))
        macro = grouped.dice.mean().loc[ids].to_numpy()
        boot[t,"patient_macro_dice"] = (macro.mean(),macro[draws].mean(1))
    rows = []
    for col in ("dice","iou","patient_macro_dice"):
        a,x = boot[.35,col]
        b,y = boot[.50,col]
        for t,value,samples in [("0.35",a,x),("0.50",b,y),("0.35-0.50",a-b,x-y)]:
            lo,hi = np.quantile(samples,[.025,.975])
            rows.append(dict(threshold=t,metric=col,estimate=value,low=lo,high=hi))
    pd.DataFrame(rows).to_csv(out/"bootstrap_ci.csv",index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=["smoke","full"],default="full")
    parser.add_argument("--run",type=Path,default=ROOT/"resnet50_unet")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--replay",action="store_true",help="Also replay the checkpoint in smoke mode (automatic in full mode)")
    args = parser.parse_args()
    if any(args.out.resolve().is_relative_to(source.resolve()) for source in (args.run, ROOT/"resnet50_unet")):
        parser.error("Audit output must be outside original run")
    args.out.mkdir(parents=True,exist_ok=True)
    receipt = args.out/"audit_summary.json"
    receipt.write_text(json.dumps({"status":"RUNNING","passed":False}))
    try:
        scores = None
        evidence = None
        if args.replay or args.mode == "full":
            from train.seg_replay import replay
            evidence = replay(args.run,args.out,args.mode=="smoke")
            if evidence["differing_u16"] == evidence["differing_mask"] == 0:
                scores = pd.read_csv(args.out/"checkpoint_replay_sweep.csv")
        result = audit(args.run,args.out,args.mode=="smoke",scores)
        if evidence is not None:
            result["passed"] &= scores is not None and evidence.get("unexplained_grid_pixels",0) == 0
            result["checkpoint_replay"] = evidence
            (args.out/"audit_summary.json").write_text(json.dumps(result,indent=2))
    except Exception as exc:
        receipt.write_text(json.dumps({"passed":False,"error":str(exc)},indent=2))
        raise
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()


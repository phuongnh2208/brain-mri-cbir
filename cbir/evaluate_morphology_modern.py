"""Stage 4.4.3-modern-v1: Đánh giá tương đồng hình thái 2D cho các encoder ConvNeXt hiện đại.

Phiên bản thực nghiệm riêng biệt, KHÔNG chỉnh sửa hay ghi đè protocol 4.4.2.1-v1 đã khóa.
Tái sử dụng trực tiếp bộ đo hình thái học đã kiểm chứng từ Stage 4.4.2.1 (CPU, GT mask chỉ vào bộ chấm).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .evaluate_morphology import cached, features, random_prefixes, smoke_indices, uncertainty
from .extract import LABEL, PID, disjoint, fingerprint
from .faiss_index import build, search
from .morphology_metrics import first_per_pid, ideal_gains, metrics
from .morphology_relevance import VARIANTS, fit, gains, transform

DEFAULT_CFG = Path("configs/morphology_modern.yaml")


def load_rankings(encoder_dirs: dict[str, Path], smoke: bool):
    orders: dict[str, np.ndarray] = {}
    cosine: dict[str, np.ndarray] = {}
    provenance: dict[str, list[str]] = {}
    gref = qref = None

    for name, folder in encoder_dirs.items():
        if not folder.is_dir():
            raise FileNotFoundError(
                f"Không tìm thấy thư mục cache của encoder '{name}': {folder}. "
                "Hãy chạy Global Retrieval Validation cho encoder này trước."
            )
        frame, x, gkey = cached(folder, "gallery")
        if smoke:
            gi, qi = smoke_indices(frame)
            g, q = frame.iloc[gi], frame.iloc[qi]
            a, b = x[gi], x[qi]
            qkey = gkey
        else:
            q, b, qkey = cached(folder, "query")
            g, a = frame, x
            saved = pd.read_csv(folder / "image_top10.csv")
            qi = pd.Index(q.image_id).get_indexer(saved.query_id)
            gi = pd.Index(g.image_id).get_indexer(saved.gallery_id)
            if min(qi.min(), gi.min()) < 0 or len(saved) != 10 * len(q):
                raise ValueError(f"Invalid Top-10 reference in {folder}")
            reference = np.einsum("ij,ij->i", b[qi], a[gi])
            if not np.allclose(reference, saved.similarity, atol=2e-5, rtol=0):
                raise ValueError(f"Query vectors disagree with saved Top-10 reference in {folder}")
        g = g.reset_index(drop=True)
        q = q.reset_index(drop=True)
        disjoint(g, q)
        if orders:
            pd.testing.assert_frame_equal(g, gref)
            pd.testing.assert_frame_equal(q, qref)
        gref, qref = g, q
        scores, order = search(build(a), b)
        orders[name] = order
        cosine[name] = np.take_along_axis(scores, np.argsort(order, axis=1), axis=1)
        provenance[name] = [gkey, qkey]
    return gref, qref, orders, cosine, provenance


def evaluate_modern(cfg: dict, encoder_names: list[str], smoke: bool, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    encoder_dirs = {name: Path(cfg["encoders"][name]) for name in encoder_names}
    g, q, orders, cosine, keys = load_rankings(encoder_dirs, smoke)
    np.savez(out / "ranking_scores.npz", **cosine)
    tables = list(zip(features(g), features(q)))
    rows = []
    examples = []
    fits = {}
    repeats = 20 if smoke else int(cfg["random_repeats"])

    for policy, (gf, qf) in enumerate(tables):
        gf.assign(role="gallery").to_csv(out / f"gallery_features_{policy}.csv", index=False)
        qf.assign(role="query").to_csv(out / f"query_features_{policy}.csv", index=False)
        variants = ["full_mask"] if policy else [v for v in VARIANTS if v != "full_mask"]
        prepared = {}
        for variant in variants:
            model = fit(gf, variant)
            fits[variant] = model
            prepared[variant] = (transform(gf, model), transform(qf, model))

        for i, r in qf.loc[qf.valid].iterrows():
            cand = np.flatnonzero(gf.valid & gf[LABEL].eq(r[LABEL]))
            pids = gf[PID].to_numpy()[cand]
            rngseed = int(cfg["seed"]) + i
            random_image, random_diverse, uniform = random_prefixes(pids, repeats, rngseed)
            local = np.full(len(g), -1)
            local[cand] = np.arange(len(cand))
            for diverse in (False, True):
                mode = "patient_diverse" if diverse else "image"
                prefixes = {"random": random_diverse if diverse else random_image}
                if diverse:
                    prefixes["random_uniform_pid"] = uniform
                for name in encoder_names:
                    order = local[orders[name][i]]
                    order = order[order >= 0]
                    prefixes[name] = (first_per_pid(order, pids) if diverse else order)[:10]
                for variant, (gx, qx) in prepared.items():
                    distance = np.abs(gx[cand] - qx[i]).sum(axis=1)
                    for graded in (False, True):
                        gain = gains(distance, fits[variant]["thresholds"][r[LABEL]], graded)
                        ideal = ideal_gains(gain, pids, diverse)
                        _, frequencies = np.unique(gain, return_counts=True)
                        tie_fraction = (frequencies * (frequencies - 1)).sum() / max(1, len(gain) * (len(gain) - 1))
                        for name, prefix in prefixes.items():
                            m = metrics(prefix, distance, gain, ideal)
                            record = {
                                "model": name,
                                "variant": variant,
                                "gain": "graded" if graded else "continuous",
                                "mode": mode,
                                "query_id": r.image_id,
                                PID: r[PID],
                                LABEL: r[LABEL],
                                "candidates": len(ideal),
                                "equal_gain_pairs": tie_fraction,
                                "gain_spread": np.ptp(np.quantile(gain, [0.1, 0.9])) if len(gain) else np.nan,
                            }
                            for k, val in m.items():
                                record[k] = np.mean(val)
                            if name.startswith("random"):
                                record["sd_ndcg10"] = np.std(m["ndcg10"])
                            rows.append(record)
                            if variant == "main" and not graded and not diverse and name in encoder_names:
                                for rank, j in enumerate(prefix[:5], 1):
                                    examples.append(
                                        dict(
                                            model=name,
                                            query_id=r.image_id,
                                            rank=rank,
                                            gallery_id=g.image_id.iat[cand[j]],
                                            cosine=cosine[name][i, cand[j]],
                                            gain=gain[j],
                                            distance=distance[j],
                                        )
                                    )

    df = pd.DataFrame(rows)
    gallery_features, query_features = tables[0]
    area_edges = gallery_features.loc[gallery_features.valid, "log_area"].quantile([0.25, 0.5, 0.75]).to_numpy()
    query_area = query_features.set_index("image_id").log_area
    df["train_area_quartile"] = 1 + np.searchsorted(area_edges, df.query_id.map(query_area))
    join = ["variant", "mode", "gain", "query_id"]
    baseline = df[df.model == "random"][join + ["ndcg10"]].rename(columns={"ndcg10": "random_ndcg10"})
    df = df.merge(baseline, on=join, validate="many_to_one")
    df["delta_random"] = df.ndcg10 - df.random_ndcg10
    df["random_headroom"] = 1 - df.random_ndcg10
    df.to_csv(out / "per_query.csv", index=False)
    pd.DataFrame(examples).to_csv(out / "top5.csv", index=False)

    groups = ["variant", "gain", "mode", "model"]
    cols = ["ndcg5", "ndcg10", "distance5", "distance10", "delta_random", "random_headroom"]
    classes = df.groupby(groups + [LABEL])[cols].mean()
    patients = df.groupby(groups + [PID])[cols].mean()
    classes.to_csv(out / "classes.csv")
    patients.to_csv(out / "patients.csv")
    df.groupby(groups + ["train_area_quartile"])[cols].mean().to_csv(out / "area_strata.csv")

    summary = df.groupby(groups)[cols].mean()
    summary["macro_ndcg10"] = classes.ndcg10.groupby(level=groups).mean()
    summary["patient_ndcg10"] = patients.ndcg10.groupby(level=groups).mean()
    summary["valid_queries"] = df.groupby(groups).ndcg10.count()
    summary["idcg_zero"] = df.idcg10.eq(0).groupby([df[k] for k in groups]).sum()
    summary.to_csv(out / "summary.csv")

    (out / "fit.json").write_text(json.dumps(fits, indent=2), encoding="utf8")
    (out / "run.json").write_text(
        json.dumps(
            dict(
                version=cfg["version"],
                base_protocol=cfg.get("base_protocol", "4.4.2.1-v1"),
                config=fingerprint(cfg),
                encoders=encoder_names,
                smoke=smoke,
                cache=keys,
                train_ids=list(g.image_id),
                query_ids=list(q.image_id),
                random_repeats=repeats,
                train_log_area_quartiles=area_edges.tolist(),
            ),
            indent=2,
        ),
        encoding="utf8",
    )
    uncertainty(df, cfg, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CFG))
    ap.add_argument("--split", choices=["smoke", "val"], default="smoke")
    ap.add_argument(
        "--encoders",
        nargs="+",
        default=None,
        help="Danh sách encoder cần đánh giá (mặc định dùng toàn bộ encoder trong config)",
    )
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf8"))
    encoder_names = args.encoders if args.encoders else list(cfg["encoders"].keys())
    out = Path(cfg["output"]) / cfg["version"] / ("train_smoke" if args.split == "smoke" else "validation")
    evaluate_modern(cfg, encoder_names, smoke=(args.split == "smoke"), out=out)
    print(f"OK: Đã hoàn tất đánh giá hình thái học {cfg['version']} ({args.split}) tại {out}")


if __name__ == "__main__":
    main()

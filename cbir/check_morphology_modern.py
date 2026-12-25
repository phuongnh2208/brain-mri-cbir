"""Independent NumPy float64 replay checker for Stage 4.4.3-modern-v1 morphology results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .evaluate_morphology import cached, features, smoke_indices
from .extract import LABEL, PID, disjoint, fingerprint
from .morphology_audit import AGG, GROUP, KEY, audit_scores, compare, random_orders, read_csv, require
from .morphology_lock import CFG as LOCKED_CFG, verify_lock
from .morphology_relevance import VARIANTS, fit

DEFAULT_CFG = Path("configs/morphology_modern.yaml")


def check_modern(out: Path, cfg: dict) -> None:
    # 1. Xác minh protocol khóa gốc 4.4.2.1-v1 vẫn PASS
    verify_lock(yaml.safe_load(LOCKED_CFG.read_text(encoding="utf8")))

    run = json.loads((out / "run.json").read_text(encoding="utf8"))
    encoders = run["encoders"]
    smoke = bool(run["smoke"])
    require(run["version"] == cfg["version"] and run["config"] == fingerprint(cfg), "Version/config mismatch")
    require(run["random_repeats"] == (20 if smoke else int(cfg["random_repeats"])), "Random repeats mismatch")
    require(set(run["cache"]) == set(encoders), "Encoder roster mismatch")

    ranks: dict[str, np.ndarray] = {}
    cos: dict[str, np.ndarray] = {}
    gref = qref = None
    with np.load(out / "ranking_scores.npz", allow_pickle=False) as witness:
        require(set(witness.files) == set(encoders), "Missing ranking witness")
        for name in encoders:
            folder = Path(cfg["encoders"][name])
            frame, x, gkey = cached(folder, "gallery")
            if smoke:
                gi, qi = smoke_indices(frame)
                g, q = frame.iloc[gi], frame.iloc[qi]
                a, b = x[gi], x[qi]
                qkey = gkey
            else:
                g, a = frame, x
                q, b, qkey = cached(folder, "query")
            g, q = g.reset_index(drop=True), q.reset_index(drop=True)
            disjoint(g, q)
            require(
                run["cache"][name] == [gkey, qkey]
                and list(g.image_id) == run["train_ids"]
                and list(q.image_id) == run["query_ids"],
                f"Cache/ID mismatch for {name}",
            )
            if ranks:
                pd.testing.assert_frame_equal(gref, g)
                pd.testing.assert_frame_equal(qref, q)
            gref, qref = g, q
            ref = b.astype("float64") @ a.astype("float64").T
            actual = witness[name]
            require(actual.shape == ref.shape and actual.dtype == np.float32, "Invalid score matrix")
            np.testing.assert_allclose(actual, ref, rtol=0, atol=2e-6)
            order = np.argsort(-ref, axis=1, kind="stable")
            observed = np.argsort(-actual, axis=1, kind="stable")
            ideal = np.take_along_axis(ref, order, axis=1)
            replay = np.take_along_axis(ref, observed, axis=1)
            require(
                np.all(ideal - replay <= 4.000001e-6) and np.all(replay - ideal <= 4.000001e-6),
                "Ranking disagrees outside near-tie bound",
            )
            diff = np.any(order != observed, axis=1)
            order[diff] = observed[diff]
            ranks[name] = order
            cos[name] = actual

    fits = json.loads((out / "fit.json").read_text(encoding="utf8"))
    require(set(fits) == set(VARIANTS) and len(VARIANTS) == 12, "Variant roster mismatch")

    rows = []
    examples = []
    for policy, (gf, qf) in enumerate(zip(features(gref), features(qref))):
        for role, frame in [("gallery", gf), ("query", qf)]:
            saved = read_csv(out / f"{role}_features_{policy}.csv")
            expected = frame.assign(role=role).mask(frame.assign(role=role).eq(""))
            pd.testing.assert_frame_equal(expected, saved, check_dtype=False, rtol=1e-12, atol=1e-12)
        if policy == 0:
            edges = gf.loc[gf.valid, "log_area"].quantile([0.25, 0.5, 0.75]).to_numpy()
            np.testing.assert_allclose(edges, run["train_log_area_quartiles"])
            area = 1 + np.searchsorted(edges, qf.log_area)
        variants = [v for v in VARIANTS if (v == "full_mask") == bool(policy)]
        vectors = {}
        for v in variants:
            fitted = fit(gf, v)
            require(fitted == fits[v], f"Train fit mismatch: {v}")
            def vec_fn(f):
                return np.column_stack(
                    [(f[k].to_numpy() - fitted["median"][k]) * w / fitted["scale"][k] for k, w in fitted["weights"].items()]
                )
            vectors[v] = (vec_fn(gf), vec_fn(qf))

        for i, r in qf[qf.valid].iterrows():
            cand = np.flatnonzero(gf.valid & gf[LABEL].eq(r[LABEL]))
            pids = gf[PID].to_numpy()[cand]
            images, diverses, uniform = random_orders(pids, run["random_repeats"], int(cfg["seed"]) + i)
            local = np.full(len(gref), -1)
            local[cand] = np.arange(len(cand))
            subsets = {name: local[order[i]][local[order[i]] >= 0] for name, order in ranks.items()}
            for v, (gx, qx) in vectors.items():
                distance = np.sum(np.abs(gx[cand] - qx[i]), axis=1)
                require(np.isfinite(distance).all(), "Nonfinite eligible distance")
                for kind in ["continuous", "graded"]:
                    threshold = fits[v]["thresholds"][r[LABEL]]
                    gain = np.exp(-distance) if kind == "continuous" else np.sum(distance[:, None] <= threshold, axis=1)
                    _, counts = np.unique(gain, return_counts=True)
                    ties = np.sum(counts * (counts - 1)) / max(len(gain) * (len(gain) - 1), 1)
                    for mode in ["image", "patient_diverse"]:
                        diverse = mode == "patient_diverse"
                        cands = pd.Series(gain).groupby(pids).max().to_numpy() if diverse else gain
                        ideal = np.sort(cands)[::-1]
                        orders = {"random": diverses if diverse else images}
                        if diverse:
                            orders["random_uniform_pid"] = uniform
                        for name, seq in subsets.items():
                            orders[name] = (seq[~pd.Index(pids[seq]).duplicated()] if diverse else seq)[:10]
                        for name, order in orders.items():
                            rec = audit_scores(distance, gain, ideal, order)
                            if name in encoders:
                                rec["sd_ndcg10"] = np.nan
                            rows.append(
                                dict(
                                    **rec, variant=v, mode=mode, gain=kind, model=name, query_id=r.image_id,
                                    **{PID: r[PID], LABEL: r[LABEL]}, candidates=len(ideal), equal_gain_pairs=ties,
                                    gain_spread=np.ptp(np.quantile(gain, [0.1, 0.9])) if len(gain) else np.nan,
                                    train_area_quartile=area[i],
                                )
                            )
                            if (v, kind, mode) == ("main", "continuous", "image") and name in encoders:
                                for j, idx in enumerate(order[:5], 1):
                                    examples.append(
                                        dict(
                                            model=name, query_id=r.image_id, rank=j,
                                            gallery_id=gref.image_id.iat[cand[idx]],
                                            cosine=cos[name][i, cand[idx]], distance=distance[idx], gain=gain[idx],
                                        )
                                    )

    df = pd.DataFrame(rows)
    join = ["variant", "gain", "mode", "query_id"]
    baseline = df.loc[df.model == "random", join + ["ndcg10"]].rename(columns={"ndcg10": "random_ndcg10"})
    df = df.merge(baseline, on=join, validate="many_to_one")
    df["delta_random"] = df.ndcg10 - df.random_ndcg10
    df["random_headroom"] = 1 - df.random_ndcg10
    grouped = df.groupby(GROUP)
    summary = grouped[AGG].mean()
    for col, unit in [("macro_ndcg10", LABEL), ("patient_ndcg10", PID)]:
        summary[col] = df.groupby(GROUP + [unit]).ndcg10.mean().groupby(level=GROUP).mean()
    summary["valid_queries"] = grouped.ndcg10.count()
    summary["idcg_zero"] = grouped.idcg10.agg(lambda values: values.eq(0).sum())

    for stem, keys, expected in [
        ("per_query", KEY, df),
        ("summary", GROUP, summary.reset_index()),
        ("top5", ["model", "query_id", "rank"], pd.DataFrame(examples)),
    ]:
        compare(expected, read_csv(out / f"{stem}.csv"), keys)
    print(f"AUDIT PASS ({cfg['version']}, smoke={smoke}): {len(df)} query rows, {len(summary)} summaries, {len(examples)} top5 ranks | encoders={encoders}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CFG))
    ap.add_argument("--split", choices=["smoke", "val"], default="smoke")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf8"))
    out = Path(cfg["output"]) / cfg["version"] / ("train_smoke" if args.split == "smoke" else "validation")
    check_modern(out, cfg)


if __name__ == "__main__":
    main()

"""Check output coverage and recompute the saved example ranks from cached vectors."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from .evaluate_morphology import CFG, rankings
from .extract import LABEL, PID, disjoint
from .morphology_relevance import transform, VARIANTS


def check(path, cfg):
    run=json.loads((path/"run.json").read_text())
    names=list(run["cache"])
    g,q,orders,scores,keys=rankings(Path(cfg["cache_root"]),names,run["smoke"])
    assert keys==run["cache"] and run["train_ids"]==list(g.image_id) and run["query_ids"]==list(q.image_id)
    gf,qf=[pd.read_csv(path/f"{role}_features_0.csv") for role in ["gallery","query"]]
    for frame,saved in [(g,gf),(q,qf)]:
        np.testing.assert_array_equal(frame.image_id,saved.image_id)
    disjoint(gf,qf)
    main=json.loads((path/"fit.json").read_text())["main"]
    gx,qx=transform(gf,main),transform(qf,main)
    examples=pd.read_csv(path/"top5.csv")
    by_query=examples.groupby(["model","query_id"])
    for i,r in qf.loc[qf.valid].iterrows():
        for name in names:
            order=orders[name][i]
            ids=order[(gf.valid & gf[LABEL].eq(r[LABEL])).to_numpy()[order]][:5]
            if not len(ids):
                continue
            got=by_query.get_group((name,r.image_id)).sort_values("rank")
            np.testing.assert_array_equal(got.gallery_id,g.image_id.iloc[ids])
            np.testing.assert_allclose(got.cosine,scores[name][i,ids],atol=2e-6)
            dist=np.abs(gx[ids]-qx[i]).sum(axis=1)
            np.testing.assert_allclose(got.gain,np.exp(-dist),atol=1e-9)
    df=pd.read_csv(path/"per_query.csv")
    assert set(df.variant)==set(VARIANTS)
    assert not df.duplicated(["model","variant","gain","mode","query_id"]).any()
    for v in VARIANTS:
        valid=pd.read_csv(path/f"query_features_{int(v=='full_mask')}.csv").query("valid").image_id
        for gain in ["continuous","graded"]:
            for mode in ["image","patient_diverse"]:
                sub=df.query("variant==@v and gain==@gain and mode==@mode")
                expected=set(names)|{"random"}
                if mode=="patient_diverse":
                    expected.add("random_uniform_pid")
                assert set(sub.model)==expected
                assert all(set(rows.query_id)==set(valid) for _,rows in sub.groupby("model"))
    for k in [5,10]:
        score=df[f"ndcg{k}"]
        assert score[df[f"idcg{k}"]>0].between(-1e-10,1+1e-10).all()
        assert score[df[f"idcg{k}"]==0].isna().all()
    print(f"OK: {len(names)} encoders, {len(g)} gallery, {len(q)} queries, {len(examples)} example ranks")


def output_path():
    ap=argparse.ArgumentParser()
    ap.add_argument("--split",choices=["smoke","val"],default="smoke")
    args=ap.parse_args()
    cfg=yaml.safe_load(CFG.read_text())
    return Path(cfg["output"])/("train_smoke" if args.split=="smoke" else "validation"),cfg


if __name__=="__main__":
    check(*output_path())

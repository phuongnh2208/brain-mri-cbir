"""Audit saved embeddings, ID maps, index and aggregate tables before handoff."""
import argparse
import json
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from .evaluate_global import read_config
from .extract import PID, aligned, disjoint
from .faiss_index import search, verify
from .metrics_cbir import aggregate


def check(root,models):
    summary=pd.read_csv(root/"summary.csv").set_index(["model","mode"],verify_integrity=True)
    for model in models:
        path=root/model
        g,q=[pd.read_csv(path/f"{role}.csv",dtype=str) for role in ["gallery","query"]]
        disjoint(g,q)
        if model!="random":
            info=json.loads((path/"run.json").read_text(encoding="utf8"))
            vectors=[]
            for role,frame in [("gallery",g),("query",q)]:
                with np.load(path/info["caches"][role]) as data:
                    aligned(data["x"],data["ids"],frame)
                    vectors.append(data["x"])
            index=faiss.read_index(str(path/"index.faiss"))
            np.testing.assert_array_equal(index.reconstruct_n(0,index.ntotal),vectors[0])
            sample=vectors[1][:8]
            verify(vectors[0],sample,*search(index,sample))
        for mode in ["image","patient_diverse"]:
            rows=pd.read_csv(path/f"{mode}_metrics.csv")
            np.testing.assert_array_equal(rows.query_id,q.image_id)
            stats,_,_=aggregate(rows)
            np.testing.assert_allclose(summary.loc[(model,mode),"mAP"],stats["mAP"])
            top=pd.read_csv(path/f"{mode}_top10.csv")
            if mode=="patient_diverse":
                top[PID]=top.gallery_id.map(g.set_index("image_id")[PID])
                if top.duplicated(["query_id",PID]).any():
                    raise ValueError("Duplicate patient")
        print(model,"OK",len(g),len(q))


if __name__=="__main__":
    pre=argparse.ArgumentParser(add_help=False)
    pre.add_argument("--retrieval-config",default="configs/retrieval.yaml")
    pre_args,_=pre.parse_known_args()
    rc=read_config(pre_args.retrieval_config)
    extra_models=list(rc.get("finetuned_models",[]))
    all_choices=list(dict.fromkeys(["all","random",*rc["models"],*extra_models]))
    ap=argparse.ArgumentParser()
    ap.add_argument("--retrieval-config",default="configs/retrieval.yaml")
    ap.add_argument("--split",choices=["val","test","smoke"],default="val")
    ap.add_argument("--model",default="all",choices=all_choices)
    args=ap.parse_args()
    check(Path(rc["output"])/args.split,[*rc["models"],"random"] if args.model=="all" else [args.model])

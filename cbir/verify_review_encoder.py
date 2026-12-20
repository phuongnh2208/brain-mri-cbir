"""Replay one validation image from local weights to verify Stage 4.2 provenance."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from .encoders import load
from .extract import encode


def main(name):
    root=Path("outputs/thesis_experiments/04_global_retrieval")
    folder=root/"val"/name
    info=json.loads((folder/"run.json").read_text())
    query=pd.read_csv(folder/"query.csv")
    row=query.index[query.image_id.eq("figshare_1733")].item()
    assert query.split.eq("val").all()
    device=torch.device(info["device"])
    fn,transform,actual=load(name,device,yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf8")))
    for key in ["source","preprocessing","weights","versions"]:
        assert actual[key]==info[key],key
    start=row//8*8
    vec=encode(query.image_path.iloc[start:start+8],fn,transform,device)[row-start]
    single=encode([query.image_path[row]],fn,transform,device)[0]
    with np.load(folder/info["caches"]["query"]) as data:
        assert data["ids"][row]==query.image_id[row]
        cached=data["x"][row]
    difference=float(np.max(np.abs(vec-cached)))
    assert difference<1e-4,(name,difference)
    (root/"scientific_review"/(name+"_provenance.json")).write_text(json.dumps(
        dict(model=name,**{k:actual[k] for k in ["source","weights","versions","preprocessing"]},
             dimension=len(vec),image_id=query.image_id[row],max_abs=difference,
             single_max_abs=float(abs(single-cached).max()),single_cosine=float(single@cached)),indent=2),encoding="utf8")


if __name__=="__main__":
    main(sys.argv[1])

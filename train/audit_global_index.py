"""Read-only replay of saved Validation FAISS indexes, separate from the NumPy review."""
import json
import hashlib
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

root=Path("outputs/thesis_experiments/04_global_retrieval")
rows=[]
for folder in sorted((root/"val").glob("*/index.faiss")):
    d=folder.parent
    info=json.loads((d/"run.json").read_text())
    config={k:v for k,v in info.items() if k not in ["dimension","caches"]}
    for role in ["gallery","query"]:
        frame=pd.read_csv(d/(role+".csv"))
        key=hashlib.sha256(json.dumps([config,frame.split[0],list(frame.image_id)],sort_keys=True).encode()).hexdigest()
        assert key in info["caches"][role]
        assert not (root/"smoke"/d.name/info["caches"][role]).exists()
    with np.load(d/info["caches"]["gallery"]) as gd, np.load(d/info["caches"]["query"]) as qd:
        index=faiss.read_index(str(folder))
        g,q=gd["x"],qd["x"]
        np.testing.assert_array_equal(index.reconstruct_n(0,index.ntotal),g)
        sim,ix=index.search(q,index.ntotal)
        actual=q.astype(float)@g.astype(float).T
        delta=np.max(np.abs(np.take_along_axis(actual,ix,1)-sim))
        assert delta<1e-5
        ix=np.take_along_axis(ix,np.lexsort((ix,-sim),axis=1),1)
        expected=pd.read_csv(d/"image_top10.csv")
        mismatches=int((gd["ids"][ix[:,:10]].ravel()!=expected.gallery_id).sum())
        old=pd.Index(gd["ids"]).get_indexer(expected.gallery_id).reshape(len(q),10)
        assert old.min()>=0
        score_gap=np.max(np.abs(np.take_along_axis(actual,old,1)-np.take_along_axis(actual,ix[:,:10],1)))
        assert score_gap<1e-5
        np.testing.assert_array_equal(expected.query_id,np.repeat(qd["ids"],10))
        rows.append(dict(model=d.name,cache_verified=True,top10_matches=len(expected)-mismatches,
                         changed_slots=mismatches,max_slot_score_gap=score_gap,max_abs_cosine=delta))
pd.DataFrame(rows).to_csv(root/"scientific_review"/"faiss_replay.csv",index=False)

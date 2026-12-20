import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from PIL import Image

PID = "patient_or_cluster_id"
LABEL = "class_label"


def disjoint(g, q):
    for col in ["image_id", PID, "h_pix"]:
        if col in g and set(g[col]).intersection(q[col]) - {""}:
            raise ValueError(f"Gallery/query overlap: {col}")


def splits(path, split):
    df = pd.read_csv(path, dtype=str, keep_default_na=False).query("source_dataset == 'figshare'")
    if (df.split.value_counts().to_dict() != {"train":2151,"val":458,"test":455}
        or df[PID].nunique()!=233 or df.image_id.duplicated().any()
        or df[[PID,"image_id"]].eq("").any().any() or df.groupby(PID)[LABEL].nunique().max()!=1
        or set(df[LABEL])!={"glioma","meningioma","pituitary"}):
        raise ValueError("Unexpected Figshare manifest")
    g, q = (df[df.split==s].sort_values("image_id").reset_index(drop=True) for s in ("train",split))
    disjoint(g,q)
    return g,q


def normalize(x):
    x = np.asarray(x,dtype=np.float32)
    norm = np.linalg.norm(x,axis=1,keepdims=True)
    if x.ndim!=2 or not np.isfinite(norm).all() or (norm==0).any():
        raise ValueError("Invalid embedding")
    return x/norm


def aligned(x, ids, frame):
    if (x.dtype!=np.float32 or x.ndim!=2 or len(x)!=len(frame)
        or not np.array_equal(ids,frame.image_id) or not np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-5)):
        raise ValueError("Invalid embedding cache or row order")


def fingerprint(info):
    return hashlib.sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()


@torch.inference_mode()
def encode(paths, forward, transform, device):
    images = []
    for path in paths:
        with Image.open(path) as im:
            images.append(transform(im.convert("L").convert("RGB")))
    return normalize(forward(torch.stack(images).to(device)).float().cpu().numpy())


def extract(frame, forward, transform, device, batch, cache):
    ids = frame.image_id.to_numpy(dtype=str)
    if cache.exists():
        with np.load(cache) as data:
            x = data["x"]
            aligned(x,data["ids"],frame)
            return x
    parts = []
    offset = 0
    while offset<len(frame):
        try:
            part = encode(frame.image_path.iloc[offset:offset+batch],forward,transform,device)
        except torch.cuda.OutOfMemoryError:
            if batch==1:
                raise
            batch=max(1,batch//2)
            continue
        parts.append(part)
        offset+=len(part)
    x=np.concatenate(parts)
    aligned(x,ids,frame)
    with NamedTemporaryFile(dir=cache.parent,delete=False) as f:
        np.savez(f,x=x,ids=ids)
    os.replace(f.name,cache)
    return x

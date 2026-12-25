"""Run from repository root with python -m cbir.evaluate_global."""
import argparse
import gc
import hashlib
import json
import time
import subprocess
import sys
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
import yaml

from .encoders import load
from .extract import LABEL, encode, extract, fingerprint, splits
from .faiss_index import build, search, verify
from .metrics_cbir import aggregate, evaluate


def read_config(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf8"))


def benchmark(q,forward,tf,device,index):
    def sync():
        if device.type=="cuda":
            torch.cuda.synchronize()
    samples=[]
    for path in [q.image_path.iloc[0],*q.image_path]:
        sync()
        start=time.perf_counter()
        vec=encode([path],forward,tf,device)
        sync()
        middle=time.perf_counter()
        search(index,vec)
        end=time.perf_counter()
        samples.append([(middle-start)*1000,(end-middle)*1000,(end-start)*1000])
    data=np.array(samples[1:])
    return {f"{stage}_{stat}_ms":fn(col) for stage,col in zip(["encode","search","total"],data.T)
            for stat,fn in [("mean",np.mean),("median",np.median),("p95",lambda a:np.percentile(a,95))]}


def run(name,out,g,q,cfg,rc,device):
    out.mkdir(parents=True,exist_ok=True)
    g.to_csv(out/"gallery.csv",index=False)
    q.to_csv(out/"query.csv",index=False)
    perf={}
    if name=="random":
        seed=cfg["project"]["seeds"][0]
        rng=np.random.default_rng(seed)
        orders=np.stack([rng.permutation(len(g)) for _ in range(len(q))])
        scores=np.full(orders.shape,np.nan)
        info={"seed":seed}
    else:
        if device.type=="cuda":
            torch.cuda.reset_peak_memory_stats()
        ckpt_path=rc.get("checkpoints",{}).get(name) or None
        forward,tf,info=load(name,device,cfg,checkpoint_path=ckpt_path)
        info.update(manifest_sha256=hashlib.sha256(Path(cfg["paths"]["manifest"]).read_bytes()).hexdigest(),
                    device=str(device), schema=1)
        arrays=[]
        caches={}
        for role,frame in [("gallery",g),("query",q)]:
            key=fingerprint([info,frame.split.iloc[0],list(frame.image_id)])
            cache=out/f"{role}_{key}.npz"
            arrays.append(extract(frame,forward,tf,device,rc["batch_size"],cache))
            caches[role]=cache.name
        gallery,queries=arrays
        info.update(caches=caches,dimension=gallery.shape[1])
        index=build(gallery)
        scores,orders=search(index,queries)
        verify(gallery,queries[:8],scores[:8],orders[:8])
        faiss.write_index(index,str(out/"index.faiss"))
        perf=benchmark(q,forward,tf,device,index)
        perf.update(index_bytes=(out/"index.faiss").stat().st_size,
                    peak_vram_MiB=torch.cuda.max_memory_allocated()/2**20 if device.type=="cuda" else 0)
    (out/"run.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    summaries=[]
    for mode in ["image","patient_diverse"]:
        rows,top=evaluate(g,q,orders,scores,mode)
        summary,classes,patients=aggregate(rows)
        for table,stem,idx in [(rows,"metrics",False),(top,"top10",False),(classes,"classes",True),(patients,"patients",True)]:
            table.to_csv(out/f"{mode}_{stem}.csv",index=idx)
        summaries.append(dict(model=name,mode=mode,**perf,**summary))
    pd.DataFrame(summaries).to_csv(out/"summary.csv",index=False)


def main():
    pre=argparse.ArgumentParser(add_help=False)
    pre.add_argument("--retrieval-config",default="configs/retrieval.yaml")
    pre_args,_=pre.parse_known_args()
    rc=read_config(pre_args.retrieval_config)
    cfg=read_config("configs/default.yaml")
    extra_models=list(rc.get("finetuned_models",[]))
    all_choices=list(dict.fromkeys(["all","random",*rc["models"],*extra_models]))
    ap=argparse.ArgumentParser()
    ap.add_argument("--retrieval-config",default="configs/retrieval.yaml")
    ap.add_argument("--model",choices=all_choices,default="all")
    ap.add_argument("--split",choices=["val","test"],default="val")
    ap.add_argument("--smoke",action="store_true")
    ap.add_argument("--protocol-locked",action="store_true")
    ap.add_argument("--checkpoint",default=None,help="Đường dẫn checkpoint fine-tune ghi đè cho --model")
    args=ap.parse_args()
    if args.checkpoint and args.model not in ("all","random"):
        rc.setdefault("checkpoints",{})[args.model]=args.checkpoint
    if args.split=="test" and (args.smoke or not args.protocol_locked):
        ap.error("Test requires --protocol-locked and excludes --smoke")
    if args.split=="test" and args.model not in [*rc["models"],*extra_models]:
        ap.error("Specify the encoder selected on Validation with --model")
    if sys.platform=="win32" and args.model=="all":
        for name in [*rc["models"],"random"]:
            cmd=[sys.executable,"-m","cbir.evaluate_global","--retrieval-config",args.retrieval_config,
                 "--split",args.split,"--model",name]
            if args.smoke:
                cmd.append("--smoke")
            subprocess.run(cmd,check=True)
        return
    g,q=splits(cfg["paths"]["manifest"],args.split)
    if args.smoke:
        g=g.groupby(LABEL).head(10).reset_index(drop=True)
        q=q.groupby(LABEL).head(2).reset_index(drop=True)
    root=Path(rc["output"])/("smoke" if args.smoke else args.split)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name in ([*rc["models"],"random"] if args.model=="all" else [args.model]):
        run(name,root/name,g,q,cfg,rc,device)
        gc.collect()
        torch.cuda.empty_cache()
    pd.concat([pd.read_csv(path) for path in sorted(root.glob("*/summary.csv"))]).to_csv(root/"summary.csv",index=False)


if __name__=="__main__":
    main()

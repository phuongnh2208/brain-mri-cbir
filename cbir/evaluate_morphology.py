"""CPU evaluator. Default smoke uses only rows and embeddings from the Train gallery."""
import argparse
import hashlib
import faiss
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import yaml

from .extract import PID, LABEL, aligned, disjoint, fingerprint
from .faiss_index import build, search
from .morphology_features import measure
from .morphology_relevance import fit, gains, transform, VARIANTS
from .morphology_metrics import first_per_pid, ideal_gains, metrics
from .morphology_lock import verify_lock, result_dir

CFG = Path("configs/morphology.yaml")


def cached(folder,role):
    info=json.loads((folder/"run.json").read_text(encoding="utf8"))
    frame=pd.read_csv(folder/(role+".csv"),keep_default_na=False)
    split="train" if role=="gallery" else "val"
    if (not frame.split.eq(split).all() or not frame.source_dataset.eq("figshare").all()
        or not frame.image_id.is_monotonic_increasing or not frame.image_id.is_unique
        or len(frame)!={"train":2151,"val":458}[split] or frame[PID].eq("").any()):
        raise ValueError("Unexpected cache cohort")
    header={k:v for k,v in info.items() if k not in ["caches","dimension"]}
    key=fingerprint([header,split,list(frame.image_id)])
    name=info["caches"][role]
    if name!=f"{role}_{key}.npz" or info["name"]!=folder.name:
        raise ValueError("Cache fingerprint mismatch")
    with np.load(folder/name,allow_pickle=False) as data:
        x=data["x"]
        aligned(x,data["ids"],frame)
    if x.shape[1]!=info["dimension"]:
        raise ValueError("Cache dimension mismatch")
    if role=="gallery":
        index=faiss.read_index(str(folder/"index.faiss"))
        if not np.array_equal(index.reconstruct_n(0,index.ntotal),x):
            raise ValueError("Gallery differs from Stage 4.2 index")
    return frame,x,name


def smoke_indices(g):
    gallery,query=[],[]
    for _,f in g.groupby(LABEL):
        groups=list(f.groupby(PID,sort=True))
        for _,rows in groups[:6]:
            gallery.extend(rows.index[:3])
        for _,rows in groups[6:8]:
            query.append(rows.index[0])
    return sorted(gallery),sorted(query)


def rankings(root,models,smoke):
    orders={}; cosine={}; provenance={}
    for name in models:
        frame,x,gkey=cached(root/name,"gallery")
        if smoke:
            gi,qi=smoke_indices(frame)
            g,q=frame.iloc[gi],frame.iloc[qi]
            a,b=x[gi],x[qi]
            qkey=gkey
        else:
            q,b,qkey=cached(root/name,"query")
            g,a=frame,x
            saved=pd.read_csv(root/name/"image_top10.csv")
            qi=pd.Index(q.image_id).get_indexer(saved.query_id)
            gi=pd.Index(g.image_id).get_indexer(saved.gallery_id)
            if min(qi.min(),gi.min())<0 or len(saved)!=10*len(q):
                raise ValueError("Invalid Stage 4.2 Top-10 reference")
            reference=np.einsum("ij,ij->i",b[qi],a[gi])
            if not np.allclose(reference,saved.similarity,atol=2e-5,rtol=0):
                raise ValueError("Query vectors disagree with Stage 4.2 reference")
        g=g.reset_index(drop=True); q=q.reset_index(drop=True)
        disjoint(g,q)
        if orders:
            pd.testing.assert_frame_equal(g,gref)
            pd.testing.assert_frame_equal(q,qref)
        gref,qref=g,q
        scores,order=search(build(a),b)
        orders[name]=order
        cosine[name]=np.take_along_axis(scores,np.argsort(order,axis=1),axis=1)
        provenance[name]=[gkey,qkey]
    return gref,qref,orders,cosine,provenance


def features(frame):
    records=[[],[]]
    for row in frame.to_dict("records"):
        try:
            path=Path(row["mask_path"])
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            with Image.open(path) as mask, Image.open(row["image_path"]) as image:
                if mask.size!=image.size:
                    raise ValueError("dimension_mismatch")
                arr=np.asarray(mask)
            pair=[measure(arr,full=False)]
            pair.append(measure(arr,full=True) if pair[0]["components"]>1 else pair[0])
        except (ValueError,OSError) as exc:
            digest=""
            pair=[{"valid":False,"reason":str(exc)}]*2
        for target,values in zip(records,pair):
            target.append({**row,"mask_sha256":digest,**values})
    return [pd.DataFrame(r) for r in records]


def random_prefixes(pids,repeats,seed):
    rng=np.random.default_rng(seed)
    perms=np.array([rng.permutation(len(pids)) for _ in range(repeats)])
    diverse=np.stack([first_per_pid(o,pids)[:10] for o in perms])
    groups=[np.flatnonzero(pids==p) for p in np.unique(pids)]
    # Uniform PID without replacement, then uniform slice for each selected PID.
    chosen=np.array([rng.permutation(len(groups))[:10] for _ in range(repeats)],dtype=int)
    uniform=np.zeros_like(chosen)
    for j,group in enumerate(groups):
        mask=chosen==j
        uniform[mask]=rng.choice(group,int(mask.sum()))
    return perms[:,:10],diverse,uniform


def evaluate(cfg,smoke,out):
    lock=verify_lock(cfg)
    root=Path(cfg["cache_root"])
    names=yaml.safe_load(Path("configs/retrieval.yaml").read_text())["models"]
    g,q,orders,cosine,keys=rankings(root,names,smoke)
    np.savez(out/"ranking_scores.npz",**cosine)
    tables=list(zip(features(g),features(q)))
    # Feature policy can change validity; share exactly the same eligible set across models.
    rows=[]; examples=[]; fits={}; repeats=20 if smoke else cfg["random_repeats"]
    for policy,(gf,qf) in enumerate(tables):
        gf.assign(role="gallery").to_csv(out/f"gallery_features_{policy}.csv",index=False)
        qf.assign(role="query").to_csv(out/f"query_features_{policy}.csv",index=False)
        variants=["full_mask"] if policy else [v for v in VARIANTS if v!="full_mask"]
        prepared={}
        for variant in variants:
            model=fit(gf,variant)
            fits[variant]=model
            prepared[variant]=(transform(gf,model),transform(qf,model))
        for i,r in qf.loc[qf.valid].iterrows():
            cand=np.flatnonzero(gf.valid & gf[LABEL].eq(r[LABEL]))
            pids=gf[PID].to_numpy()[cand]
            rngseed=cfg["seed"]+i
            random_image,random_diverse,uniform=random_prefixes(pids,repeats,rngseed)
            local=np.full(len(g),-1)
            local[cand]=np.arange(len(cand))
            for diverse in (False,True):
                mode="patient_diverse" if diverse else "image"
                prefixes={"random":random_diverse if diverse else random_image}
                if diverse:
                    prefixes["random_uniform_pid"]=uniform
                for name in names:
                    order=local[orders[name][i]]
                    order=order[order>=0]
                    prefixes[name]=(first_per_pid(order,pids) if diverse else order)[:10]
                for variant,(gx,qx) in prepared.items():
                    distance=np.abs(gx[cand]-qx[i]).sum(axis=1)
                    for graded in (False,True):
                        gain=gains(distance,fits[variant]["thresholds"][r[LABEL]],graded)
                        ideal=ideal_gains(gain,pids,diverse)
                        _,frequencies=np.unique(gain,return_counts=True)
                        tie_fraction=(frequencies*(frequencies-1)).sum()/max(1,len(gain)*(len(gain)-1))
                        for name,prefix in prefixes.items():
                            m=metrics(prefix,distance,gain,ideal)
                            record={"model":name,"variant":variant,"gain":"graded" if graded else "continuous",
                                    "mode":mode,"query_id":r.image_id,PID:r[PID],LABEL:r[LABEL],
                                    "candidates":len(ideal),"equal_gain_pairs":tie_fraction,
                                    "gain_spread":np.ptp(np.quantile(gain,[.1,.9])) if len(gain) else np.nan}
                            for k,val in m.items():
                                record[k]=np.mean(val)
                            if name.startswith("random"):
                                record["sd_ndcg10"]=np.std(m["ndcg10"])
                            rows.append(record)
                            if variant=="main" and not graded and not diverse and name in names:
                                for rank,j in enumerate(prefix[:5],1):
                                    examples.append(dict(model=name,query_id=r.image_id,rank=rank,
                                        gallery_id=g.image_id.iat[cand[j]],cosine=cosine[name][i,cand[j]],
                                        gain=gain[j],distance=distance[j]))
    df=pd.DataFrame(rows)
    gallery_features,query_features=tables[0]
    area_edges=gallery_features.loc[gallery_features.valid,"log_area"].quantile([.25,.5,.75]).to_numpy()
    query_area=query_features.set_index("image_id").log_area
    df["train_area_quartile"]=1+np.searchsorted(area_edges,df.query_id.map(query_area))
    join=["variant","mode","gain","query_id"]
    baseline=df[df.model=="random"][join+["ndcg10"]].rename(columns={"ndcg10":"random_ndcg10"})
    df=df.merge(baseline,on=join,validate="many_to_one")
    df["delta_random"]=df.ndcg10-df.random_ndcg10
    df["random_headroom"]=1-df.random_ndcg10
    df.to_csv(out/"per_query.csv",index=False)
    pd.DataFrame(examples).to_csv(out/"top5.csv",index=False)
    groups=["variant","gain","mode","model"]
    cols=["ndcg5","ndcg10","distance5","distance10","delta_random","random_headroom"]
    classes=df.groupby(groups+[LABEL])[cols].mean()
    patients=df.groupby(groups+[PID])[cols].mean()
    classes.to_csv(out/"classes.csv"); patients.to_csv(out/"patients.csv")
    df.groupby(groups+["train_area_quartile"])[cols].mean().to_csv(out/"area_strata.csv")
    summary=df.groupby(groups)[cols].mean()
    summary["macro_ndcg10"]=classes.ndcg10.groupby(level=groups).mean()
    summary["patient_ndcg10"]=patients.ndcg10.groupby(level=groups).mean()
    summary["valid_queries"]=df.groupby(groups).ndcg10.count()
    summary["idcg_zero"]=df.idcg10.eq(0).groupby([df[k] for k in groups]).sum()
    summary.to_csv(out/"summary.csv")
    if not smoke:
        semantic=pd.read_csv(root/"summary.csv").query("mode=='image'").set_index("model")
        comparison=summary.xs(("main","continuous","image")).loc[names].join(
            semantic[["mAP","total_median_ms","total_p95_ms","peak_vram_MiB"]])
        comparison["pareto"]=[not ((comparison.mAP>=r.mAP)&(comparison.ndcg10>=r.ndcg10)&
            ((comparison.mAP>r.mAP)|(comparison.ndcg10>r.ndcg10))).any() for r in comparison.itertuples()]
        comparison["semantic_leader"]=comparison.mAP.eq(comparison.mAP.max())
        comparison["morphology_leader"]=comparison.ndcg10.eq(comparison.ndcg10.max())
        comparison.to_csv(out/"encoder_comparison.csv")
    (out/"fit.json").write_text(json.dumps(fits,indent=2))
    (out/"run.json").write_text(json.dumps(dict(protocol_lock=lock,version=cfg["version"],config=fingerprint(cfg),smoke=smoke,
        cache=keys,train_ids=list(g.image_id),query_ids=list(q.image_id),random_repeats=repeats,
        train_log_area_quartiles=area_edges.tolist()),indent=2))
    uncertainty(df,cfg,out)


def uncertainty(df,cfg,out):
    import itertools
    main=df.query("variant=='main' and gain=='continuous' and mode=='image'")
    wide=main.pivot(index=[PID,"query_id"],columns="model",values="ndcg10")
    grouped=wide.groupby(level=0)
    sums,counts=grouped.sum(),grouped.count()
    n=len(sums)
    weights=np.random.default_rng(cfg["seed"]).multinomial(n,[1/n]*n,cfg["bootstrap_repeats"])
    labels=main.groupby(PID)[LABEL].first().reindex(sums.index)
    with np.errstate(divide="ignore",invalid="ignore"):
        class_means=[(weights[:,labels==c]@sums[labels==c].to_numpy())/
                     (weights[:,labels==c]@counts[labels==c].to_numpy()) for c in labels.unique()]
        distributions={"image":(weights@sums.to_numpy())/(weights@counts.to_numpy()),
                       "macro_class":np.mean(class_means,axis=0),
                       "patient":(weights@(sums/counts).to_numpy())/n}
    records=[]
    for a,b in [(j,None) for j in range(len(sums.columns))]+list(itertools.combinations(range(len(sums.columns)),2)):
        for unit,samples in distributions.items():
            v=samples[:,a] if b is None else samples[:,a]-samples[:,b]
            records.append(dict(average=unit,model=sums.columns[a],reference="" if b is None else sums.columns[b],
                                valid_draws=np.isfinite(v).sum(),low=np.nanquantile(v,.025),high=np.nanquantile(v,.975)))
    pd.DataFrame(records).to_csv(out/"bootstrap.csv",index=False)
    ((sums.sum()-sums)/(counts.sum()-counts)).to_csv(out/"leave_one_pid_out.csv")


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--split",choices=["smoke","val"],default="smoke")
    ap.add_argument("--protocol-locked",action="store_true")
    args=ap.parse_args()
    if args.split=="val" and not args.protocol_locked:
        ap.error("Validation requires a documented protocol and encoder-selection lock")
    cfg=yaml.safe_load(CFG.read_text())
    verify_lock(cfg)
    out=result_dir(cfg,args.split=="smoke")
    out.mkdir(parents=True,exist_ok=True)
    evaluate(cfg,args.split=="smoke",out)


if __name__=="__main__":
    main()

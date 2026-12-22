"""Numerical reference for the integrity audit. Does not call the production scorer."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from .evaluate_morphology import cached, smoke_indices, features
from .extract import PID, LABEL, disjoint, fingerprint
from .morphology_lock import MODELS, verify_lock
from .morphology_relevance import VARIANTS, fit

GROUP=["variant","gain","mode","model"]
KEY=GROUP+["query_id"]
AGG=["ndcg5","ndcg10","distance5","distance10","delta_random","random_headroom"]


def require(condition,message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    return pd.read_csv(path,float_precision="round_trip")


def compare(expected,actual,keys):
    """Exact keys and missingness, explicit numerical tolerance for CSV round trips."""
    a=expected.set_index(keys,verify_integrity=True).sort_index()
    b=actual.set_index(keys,verify_integrity=True).sort_index()
    pd.testing.assert_index_equal(a.index,b.index)
    require(set(a.columns)==set(b.columns),"Unexpected columns")
    for col in a:
        if pd.api.types.is_numeric_dtype(a[col]):
            atol=6e-8 if col=="cosine" else 2e-10
            np.testing.assert_allclose(b[col],a[col],rtol=2e-10,atol=atol,equal_nan=True,err_msg=col)
        else:
            pd.testing.assert_series_equal(a[col],b[col],check_dtype=False)


def check_run(cfg,run,smoke):
    lock=verify_lock(cfg)
    require(run["protocol_lock"]==lock and run["version"]==lock["version"]
            and run["config"]==fingerprint(cfg),"Configuration/version mismatch")
    require(run["smoke"] is smoke and set(run["cache"])==set(MODELS),"Split or encoder roster mismatch")
    require(run["random_repeats"]==(20 if smoke else lock["random_repeats"]),"Random repeats mismatch")


def embeddings(path,cfg,run):
    ranks={}; cos={}
    with np.load(path/"ranking_scores.npz",allow_pickle=False) as witness:
        require(set(witness.files)==set(MODELS),"Missing ranking witness")
        for name in MODELS:
            folder=Path(cfg["cache_root"])/name
            frame,x,gkey=cached(folder,"gallery")
            if run["smoke"]:
                gi,qi=smoke_indices(frame)
                g,q=frame.iloc[gi],frame.iloc[qi]
                a,b=x[gi],x[qi]
                qkey=gkey
            else:
                g,a=frame,x
                q,b,qkey=cached(folder,"query")
            g,q=g.reset_index(drop=True),q.reset_index(drop=True)
            disjoint(g,q)
            require(run["cache"][name]==[gkey,qkey] and list(g.image_id)==run["train_ids"]
                    and list(q.image_id)==run["query_ids"],"Cache/ID mismatch")
            if ranks:
                pd.testing.assert_frame_equal(gref,g)
                pd.testing.assert_frame_equal(qref,q)
            gref,qref=g,q
            ref=b.astype("float64")@a.astype("float64").T
            actual=witness[name]
            require(actual.shape==ref.shape and actual.dtype==np.float32,"Invalid score matrix")
            np.testing.assert_allclose(actual,ref,rtol=0,atol=2e-6)
            order=np.argsort(-ref,axis=1,kind="stable")
            observed=np.argsort(-actual,axis=1,kind="stable")
            # Only numerically unresolved positions may use the recorded FP32 order.
            ideal=np.take_along_axis(ref,order,axis=1)
            replay=np.take_along_axis(ref,observed,axis=1)
            require(np.all(ideal-replay<=4.000001e-6) and np.all(replay-ideal<=4.000001e-6),
                    "Ranking disagrees outside the near-tie bound")
            different=np.any(order!=observed,axis=1)
            order[different]=observed[different]
            ranks[name]=order
            cos[name]=actual
    return gref,qref,ranks,cos


def random_orders(pids,repeats,seed):
    rng=np.random.default_rng(seed)
    orders=[rng.permutation(len(pids)) for _ in range(repeats)]
    images=np.stack([o[:10] for o in orders])
    diverse=np.stack([o[~pd.Index(pids[o]).duplicated()][:10] for o in orders])
    distinct=np.unique(pids)
    choice=np.array([rng.permutation(len(distinct))[:10] for _ in orders],dtype=int)
    uniform=np.empty_like(choice)
    for j,p in enumerate(distinct):
        positions=choice==j
        uniform[positions]=rng.choice(np.flatnonzero(pids==p),positions.sum())
    return images,diverse,uniform


def audit_scores(distance,gain,ideal,orders):
    orders=np.atleast_2d(orders)
    result={}
    for k in (5,10):
        n=min(k,len(ideal))
        w=1/np.log2(np.arange(n)+2)
        best=np.sum(ideal[:n]*w)
        observed=(gain[orders[:,:n]]*w).sum(axis=1)
        ratios=observed/best if best else np.full(len(orders),np.nan)
        result.update({f"k{k}":n,f"idcg{k}":best,f"dcg{k}":observed.mean(),
                       f"ndcg{k}":ratios.mean(),f"distance{k}":distance[orders[:,:n]].mean() if n else np.nan})
        if k==10:
            result["sd_ndcg10"]=ratios.std()
    return result


def reference(path,cfg,run):
    g,q,ranks,cos=embeddings(path,cfg,run)
    fits=json.loads((path/"fit.json").read_text())
    require(set(fits)==set(VARIANTS) and len(VARIANTS)==12,"Variant roster mismatch")
    rows=[]; examples=[]
    for policy,(gf,qf) in enumerate(zip(features(g),features(q))):
        for role,frame in [("gallery",gf),("query",qf)]:
            saved=read_csv(path/f"{role}_features_{policy}.csv")
            expected=frame.assign(role=role)
            expected=expected.mask(expected.eq(""))
            pd.testing.assert_frame_equal(expected,saved,check_dtype=False,rtol=1e-12,atol=1e-12)
        if policy==0:
            edges=gf.loc[gf.valid,"log_area"].quantile([.25,.5,.75]).to_numpy()
            np.testing.assert_allclose(edges,run["train_log_area_quartiles"])
            area=1+np.searchsorted(edges,qf.log_area)
        variants=[v for v in VARIANTS if (v=="full_mask")==bool(policy)]
        vectors={}
        for v in variants:
            fitted=fit(gf,v)
            require(fitted==fits[v],f"Train fit mismatch: {v}")
            def vector(f):
                return np.column_stack([(f[k].to_numpy()-fitted["median"][k])*w/fitted["scale"][k]
                                       for k,w in fitted["weights"].items()])
            vectors[v]=(vector(gf),vector(qf))
        for i,r in qf[qf.valid].iterrows():
            cand=np.flatnonzero(gf.valid & gf[LABEL].eq(r[LABEL]))
            pids=gf[PID].to_numpy()[cand]
            images,diverses,uniform=random_orders(pids,run["random_repeats"],cfg["seed"]+i)
            local=np.full(len(g),-1)
            local[cand]=np.arange(len(cand))
            subsets={}
            for name,order in ranks.items():
                seq=local[order[i]]
                subsets[name]=seq[seq>=0]
            for v,(gx,qx) in vectors.items():
                distance=np.sum(np.abs(gx[cand]-qx[i]),axis=1)
                require(np.isfinite(distance).all(),"Nonfinite eligible distance")
                for kind in ["continuous","graded"]:
                    threshold=fits[v]["thresholds"][r[LABEL]]
                    gain=np.exp(-distance) if kind=="continuous" else np.sum(distance[:,None]<=threshold,axis=1)
                    _,counts=np.unique(gain,return_counts=True)
                    ties=np.sum(counts*(counts-1))/max(len(gain)*(len(gain)-1),1)
                    for mode in ["image","patient_diverse"]:
                        diverse=mode=="patient_diverse"
                        candidates=pd.Series(gain).groupby(pids).max().to_numpy() if diverse else gain
                        ideal=np.sort(candidates)[::-1]
                        orders={"random":diverses if diverse else images}
                        if diverse:
                            orders["random_uniform_pid"]=uniform
                        for name,seq in subsets.items():
                            orders[name]=(seq[~pd.Index(pids[seq]).duplicated()] if diverse else seq)[:10]
                        for name,order in orders.items():
                            record=audit_scores(distance,gain,ideal,order)
                            if name in MODELS:
                                record["sd_ndcg10"]=np.nan
                            rows.append(dict(**record,variant=v,mode=mode,gain=kind,model=name,query_id=r.image_id,
                                             **{PID:r[PID],LABEL:r[LABEL]},candidates=len(ideal),equal_gain_pairs=ties,
                                             gain_spread=np.ptp(np.quantile(gain,[.1,.9])) if len(gain) else np.nan,
                                             train_area_quartile=area[i]))
                            if (v,kind,mode)==("main","continuous","image") and name in MODELS:
                                for j,index in enumerate(order[:5],1):
                                    examples.append(dict(model=name,query_id=r.image_id,rank=j,gallery_id=g.image_id.iat[cand[index]],
                                                         cosine=cos[name][i,cand[index]],distance=distance[index],gain=gain[index]))
    df=pd.DataFrame(rows)
    join=["variant","gain","mode","query_id"]
    baseline=df.loc[df.model=="random",join+["ndcg10"]].rename(columns={"ndcg10":"random_ndcg10"})
    df=df.merge(baseline,on=join,validate="many_to_one")
    df["delta_random"]=df.ndcg10-df.random_ndcg10
    df["random_headroom"]=1-df.random_ndcg10
    grouped=df.groupby(GROUP)
    summary=grouped[AGG].mean()
    for col,unit in [("macro_ndcg10",LABEL),("patient_ndcg10",PID)]:
        summary[col]=df.groupby(GROUP+[unit]).ndcg10.mean().groupby(level=GROUP).mean()
    summary["valid_queries"]=grouped.ndcg10.count()
    summary["idcg_zero"]=grouped.idcg10.agg(lambda values:values.eq(0).sum())
    return df,summary.reset_index(),pd.DataFrame(examples)


def compare_files(path,expected):
    for stem,keys,frame in zip(["per_query","summary","top5"],[KEY,GROUP,["model","query_id","rank"]],expected):
        compare(frame,read_csv(path/(stem+".csv")),keys)

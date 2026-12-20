"""Reproduce Stage 4.3 from Stage 4.2 Train/Validation artifacts only."""
from pathlib import Path
from itertools import combinations
import json
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

base=Path("outputs/thesis_experiments/04_global_retrieval")
v=base/"val"
out=base/"scientific_review"
out.mkdir(exist_ok=True)
summary=pd.read_csv(v/"summary.csv")
models=["convnext_tiny","resnet50","swin_tiny","biomedclip_vitb16","dinov2_vits14","random"]
cases=["figshare_1733","figshare_1771"]
pid="patient_or_cluster_id"
label="class_label"
g=pd.read_csv(v/models[0]/"gallery.csv")
q=pd.read_csv(v/models[0]/"query.csv")
assert len(g)==2151 and len(q)==458 and q[pid].nunique()==34
for f,s in [(g,"train"),(q,"val")]:
    assert f.split.eq(s).all() and f.source_dataset.eq("figshare").all() and f.image_id.is_unique
for col in [pid,"image_id","h_pix"]:
    assert g[col].notna().all() and q[col].notna().all() and not set(g[col])&set(q[col])
gp=g[pid].to_numpy()
gl=g[label].to_numpy()
rows=[]; errors=[]; cos=[]; audit=[]; topcases=[]; comparisons=[]; bootstrap=[]
boot={}
pids=sorted(q[pid].unique())
draw=np.random.default_rng(20261220).integers(0,len(pids),(10000,len(pids)))
weights=np.array([(draw==i).sum(1) for i in range(len(pids))]).T
def saveplot(name):
    plt.tight_layout()
    plt.savefig(out/(name+".png"),dpi=300,bbox_inches="tight")
    plt.close()

fig,axes=plt.subplots(5,1,figsize=(8,12))
for m,ax in zip(models,[*axes,None]):
    d=v/m
    for frame,role in [(g,"gallery"),(q,"query")]:
        pd.testing.assert_frame_equal(pd.read_csv(d/(role+".csv")),frame)
    details=[]
    if m!="random":
        info=json.loads((d/"run.json").read_text())
        arrays=[]
        for frame,role in [(g,"gallery"),(q,"query")]:
            with np.load(d/info["caches"][role]) as data:
                np.testing.assert_array_equal(data["ids"],frame.image_id)
                a=data["x"]
                assert a.shape==(len(frame),info["dimension"]) and a.dtype==np.float32
                np.testing.assert_allclose(np.linalg.norm(a,axis=1),1,atol=1e-5)
                arrays.append(a)
        # Accumulate in float64 to expose FP32 near ties.
        sim=arrays[1].astype(float) @ arrays[0].astype(float).T
        order=np.argsort(-sim,axis=1,kind="stable")
        mask=q[label].to_numpy()[:,None]==gl
        for typ,vals in [("cùng lớp",sim[mask]),("khác lớp",sim[~mask])]:
            ax.hist(vals,bins=80,density=True,alpha=.5,label=typ)
            cos.append(dict(model=m,group=typ,mean=vals.mean(),p05=np.quantile(vals,.05),p95=np.quantile(vals,.95)))
        ax.set_title(m); ax.legend()
        top=pd.read_csv(d/"image_top10.csv")
        gi=g.set_index("image_id").index.get_indexer(top.gallery_id)
        qi=q.set_index("image_id").index.get_indexer(top.query_id)
        assert min(gi)>=0 and min(qi)>=0
        np.testing.assert_allclose(sim[qi,gi],top.similarity,atol=3e-6)
        # SVG text labels and scores in display order.
        for svg in (v/"figures").glob(m+"_top5_*.svg"):
            content=svg.read_text(encoding="utf8")
            import re
            ids=re.findall(r"<!-- (figshare_\d+) -->",content)
            assert len(ids)==6
            shown=top[top.query_id==ids[0]].head(5)
            assert ids[1:]==shown.gallery_id.tolist()
            assert all(f"{s:.4f}" in content for s in shown.similarity)
        for r in top[top.query_id.isin(cases)].to_dict("records"):
            topcases.append(dict(model=m,**r,gallery_class=gl[g.image_id.tolist().index(r["gallery_id"])]))
    else:
        rng=np.random.default_rng(42)
        order=np.stack([rng.permutation(len(g)) for _ in range(len(q))])
    for mode in ["image","patient_diverse"]:
        saved=pd.read_csv(d/f"{mode}_metrics.csv")
        measured=[]
        for i,o in enumerate(order):
            if mode=="patient_diverse":
                o=o[np.sort(np.unique(gp[o],return_index=True)[1])]
            hit=gl[o]==q[label].iat[i]
            ranks=np.flatnonzero(hit)+1
            ap=(np.arange(1,len(ranks)+1)/ranks).mean()
            discount=1/np.log2(np.arange(2,12))
            rec=dict(AP=ap,relevant=len(ranks))
            for k in [1,5,10]:
                rec[f"P@{k}"]=hit[:k].mean()
                if k>1:
                    rec[f"R@{k}"]=hit[:k].sum()/len(ranks)
                    rec[f"PID@{k}"]=len(set(gp[o[:k]]))
            rec["nDCG@10"]=hit[:10]@discount/discount[:min(len(ranks),10)].sum()
            measured.append(rec)
            if mode=="image" and m!="random":
                pos=sim[i,o[hit][0]]; neg=sim[i,o[~hit][0]]
                details.append(dict(model=m,id=q.image_id.iat[i],positive=pos,negative=neg,margin=pos-neg))
        calc=pd.DataFrame(measured)
        np.testing.assert_array_equal(saved.query_id,q.image_id)
        for col in calc:
            err=(calc[col]-saved[col]).abs()
            audit.append(dict(model=m,mode=mode,metric=col,max_abs=err.max(),mean_abs=err.mean(),n_over_1e6=(err>1e-6).sum()))
        off=summary.query("model==@m and mode==@mode").iloc[0]
        for key,val in [("mAP",calc.AP.mean()),("macro_mAP",calc.groupby(q[label]).AP.mean().mean()),("patient_mAP",calc.groupby(q[pid]).AP.mean().mean())]:
            audit.append(dict(model=m,mode=mode,metric=key,max_abs=abs(val-off[key])))
        grouped=saved.groupby(pid)
        counts=grouped.size().reindex(pids).to_numpy()
        labs=grouped[label].first().reindex(pids).to_numpy()
        def cluster_sum(col):
            return grouped[col].sum().reindex(pids).to_numpy()
        bs={}
        for k,col in [("mAP","AP"),("P@5","P@5"),("nDCG@10","nDCG@10")]:
            bs[k]=(weights@cluster_sum(col))/(weights@counts)
        bs["patient_mAP"]=weights@(cluster_sum("AP")/counts)/len(pids)
        with np.errstate(invalid="ignore"):
            bs["macro_mAP"]=np.mean([(weights[:,labs==c]@cluster_sum("AP")[labs==c])/(weights[:,labs==c]@counts[labs==c]) for c in np.unique(labs)],axis=0)
        boot[m,mode]=bs
        if mode=="image":
            saved["model"]=m
            rows.append(saved)
    errors.extend(details)
    if m in models[:3]:
        pred=pd.read_csv(Path("outputs/thesis_experiments/02_classification/predictions")/(m+"_val.csv"))
        joined=rows[-1].merge(pred,left_on="query_id",right_on="image_id",validate="one_to_one")
        assert len(joined)==458 and joined[label].equals(joined.ground_truth) and joined[pid].equals(joined.patient_id)
        comparisons.append(joined)
fig.suptitle("Cosine theo nhãn của cặp ảnh")
saveplot("cosine")
for mode in ["image","patient_diverse"]:
    for a,b in [(m,None) for m in models]+list(combinations(models[:5],2)):
        for k,s in boot[a,mode].items():
            vals=s if b is None else s-boot[b,mode][k]
            def point(m):
                return summary.query("model==@m and mode==@mode").iloc[0][k]
            bootstrap.append(dict(mode=mode,model=a,reference=b,metric=k,estimate=point(a)-(point(b) if b else 0),
                                  low=np.nanpercentile(vals,2.5),high=np.nanpercentile(vals,97.5),valid=np.isfinite(vals).sum()))
def export(data,name):
    pd.DataFrame(data).to_csv(out/(name+".csv"),index=False)
export(bootstrap,"paired_cluster_bootstrap");export(audit,"numpy_audit"); export(cos,"cosine_distribution")
export(topcases,"case_top10"); export(errors,"nearest_neighbors")
df=pd.concat(rows)
comp=pd.concat(comparisons)
export(comp,"classification_retrieval")
comp.assign(top1=comp["P@1"].eq(1)).groupby(["model","is_correct","top1"]).size().unstack(fill_value=0).plot.bar(figsize=(9,4),logy=True,title="Số ảnh theo phân loại đúng và Top-1 đúng")
saveplot("classification_retrieval")
df.pivot(index="query_id",columns="model",values="AP").plot.box(rot=20,title="AP của 458 truy vấn Validation")
saveplot("ap_distribution")
pt=df.groupby(["model",pid]).AP.mean().unstack(0)
pt.plot(figsize=(12,5),rot=90,marker=".",title="AP trung bình theo 34 PID Validation")
saveplot("patients")
bs=pd.DataFrame(bootstrap).query("metric=='mAP' and mode=='image' and reference.notna()").reset_index(drop=True)
plt.figure(figsize=(8,5))
plt.hlines(bs.index,bs.low,bs.high);plt.scatter(bs.estimate,bs.index);plt.axvline(0,color="grey")
plt.yticks(bs.index,bs.model+" − "+bs.reference);plt.xlabel("Chênh lệch mAP và CI 95%")
saveplot("paired_differences")
ceiling=[]
for m,f in df.groupby("model"):
    loss=(1-f.AP).groupby(f[pid]).sum().sort_values(ascending=False)
    ceiling.append(dict(model=m,perfect=(f.AP==1).sum(),ge99=(f.AP>=.99).sum(),lt90=(f.AP<.9).sum(),lt50=(f.AP<.5).sum(),
        p5_perfect=(f["P@5"]==1).sum(),perfect_pids=(f.groupby(pid).AP.min()==1).sum(),worst_pid=loss.index[0],top3_loss_fraction=loss.head(3).sum()/loss.sum()))
export(ceiling,"ceiling_counts")
case_masks=[]
fig,axes=plt.subplots(2,3,figsize=(10,7))
for id_,ax in zip(cases,axes):
    r=q.set_index("image_id").loc[id_]
    mask=np.asarray(Image.open(r.mask_path).convert("L"))>127
    yy,xx=np.where(mask)
    case_masks.append(dict(image_id=id_,pid=r[pid],label=r[label],area_px=len(xx),area_fraction=mask.mean(),cx=(xx.mean()+.5)/mask.shape[1],cy=(yy.mean()+.5)/mask.shape[0]))
    ax[0].imshow(Image.open(r.image_path),cmap="gray");ax[0].contour(mask,levels=[.5],colors="orange");ax[0].set_title(id_+" · "+r[label])
    t=pd.DataFrame(topcases).query("model=='convnext_tiny' and query_id==@id_").iloc[0]
    gr=g.set_index("image_id").loc[t.gallery_id]
    ax[1].imshow(Image.open(gr.image_path),cmap="gray");ax[1].set_title(f"Top-1 · {t.gallery_id}")
    ax[2].text(.05,.5,f"{gr[label]}\ncosine {t.similarity:.5f}")
    for a in ax:a.axis("off")
saveplot("error_cases")
export(case_masks,"case_masks")

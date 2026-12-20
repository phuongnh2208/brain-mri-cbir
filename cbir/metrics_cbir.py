import numpy as np
import pandas as pd

from .extract import LABEL, PID


def metrics(rel,pids):
    hit=np.flatnonzero(rel)
    count=len(hit)
    out={"relevant":count,"AP":np.mean(np.arange(1,count+1)/(hit+1)) if count else np.nan}
    for k in (1,5,10):
        top=rel[:k]
        out[f"P@{k}"]=top.sum()/k
        if k!=1:
            out[f"R@{k}"]=top.sum()/count if count else np.nan
            out[f"PID@{k}"]=len(set(pids[:k]))
    weights=1/np.log2(np.arange(2,12))
    out["nDCG@10"]=np.dot(rel[:10],weights[:len(rel[:10])])/weights[:min(10,count)].sum() if count else np.nan
    return out


def evaluate(g,q,orders,scores,mode):
    rows,top=[],[]
    labels,pids,ids=(g[c].to_numpy() for c in (LABEL,PID,"image_id"))
    for row,order,score in zip(q.to_dict("records"),orders,scores,strict=True):
        if mode=="patient_diverse":
            keep=~pd.Index(pids[order]).duplicated()
            order,score=order[keep],score[keep]
        rel=(labels[order]==row[LABEL]) & (pids[order]!=row[PID])
        key={"query_id":row["image_id"],PID:row[PID],LABEL:row[LABEL],"mode":mode}
        rows.append({**key,**metrics(rel,pids[order])})
        for rank,(idx,s) in enumerate(zip(order[:10],score[:10]),1):
            top.append({**key,"rank":rank,"gallery_id":ids[idx],"similarity":s})
    return pd.DataFrame(rows),pd.DataFrame(top)


def aggregate(frame):
    by_class=frame.groupby(LABEL).mean(numeric_only=True)
    patient=frame.groupby(PID).AP.mean()
    summary=frame.mean(numeric_only=True).rename({"AP":"mAP"}).to_dict()
    summary.update(macro_mAP=by_class.AP.mean(),patient_mAP=patient.mean(),no_relevant=int((frame.relevant==0).sum()))
    return summary,by_class,patient

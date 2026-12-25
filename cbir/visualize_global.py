import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .evaluate_global import read_config
from .extract import LABEL, aligned


def exact(frame,image_id):
    return frame.loc[image_id,"image_path"]


def figures(root):
    dest=root/"figures"
    dest.mkdir(exist_ok=True)
    def save(fig,stem):
        for ext in ["png","svg"]:
            fig.savefig(dest/f"{stem}.{ext}",dpi=300,bbox_inches="tight")
        plt.close(fig)
    results=pd.read_csv(root/"summary.csv").query("mode=='image'").set_index("model")
    for cols,title,stem in [(["mAP"],"mAP theo mô hình","map"),(["P@1","P@5","P@10"],"Độ chính xác theo K","precision"),
                            (["nDCG@10"],"nDCG ở 10 kết quả đầu","ndcg"),(["total_median_ms"],"Trung vị thời gian truy xuất (ms)","latency"),
                            (["peak_vram_MiB"],"VRAM đỉnh (MiB)","vram")]:
        ax=results[cols].plot.bar(title=title,rot=25)
        ax.set_xlabel("Mô hình")
        save(ax.figure,stem)
    distributions={}
    classes={}
    for name in results.index:
        folder=root/name
        metrics=pd.read_csv(folder/"image_metrics.csv")
        distributions[name]=metrics.AP.dropna()
        classes[name]=metrics.groupby(LABEL).AP.mean()
        if name=="random":
            continue
        info=json.loads((folder/"run.json").read_text(encoding="utf8"))
        frames={}
        vectors={}
        for role in ["query","gallery"]:
            frame=pd.read_csv(folder/f"{role}.csv",dtype=str)
            with np.load(folder/info["caches"][role]) as data:
                aligned(data["x"],data["ids"],frame)
                vectors[role]=dict(zip(data["ids"],data["x"]))
            frames[role]=frame.set_index("image_id",verify_integrity=True)
        top=pd.read_csv(folder/"image_top10.csv")
        first=top[top["rank"]==1].copy()
        first["correct"]=first.gallery_id.map(frames["gallery"][LABEL])==first[LABEL]
        for ok,group in first.groupby("correct"):
            query=group.iloc[0].query_id
            fig,axes=plt.subplots(1,6,figsize=(17,3))
            fig.suptitle(f"{name} · Top-1 {'đúng' if ok else 'sai'}")
            items=[("query",query,None)]+[("gallery",r.gallery_id,r.similarity) for r in
                                           top[top.query_id==query].head(5).itertuples()]
            for ax,(role,id_,score) in zip(axes,items):
                label=frames[role].loc[id_,LABEL]
                with Image.open(exact(frames[role],id_)) as im:
                    ax.imshow(im,cmap="gray")
                caption=f"{id_}\n{label}"
                if score is not None:
                    actual=vectors["query"][query] @ vectors["gallery"][id_]
                    if abs(actual-score)>2e-5:
                        raise ValueError(f"Similarity mismatch {query}/{id_}")
                    caption+=f"\n{score:.4f}"
                ax.set_title(caption,fontsize=9)
                ax.set(xticks=[],yticks=[])
                for spine in ax.spines.values():
                    spine.set(color="green" if label==frames["query"].loc[query,LABEL] else "red",linewidth=3)
            save(fig,f"{name}_top5_{int(ok)}")
    ax=pd.DataFrame(classes).plot.bar(title="AP trung bình theo loại u",rot=0)
    save(ax.figure,"classes")
    ax=pd.DataFrame(distributions).plot.box(title="Phân bố AP theo ảnh truy vấn",rot=25)
    save(ax.figure,"distribution")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--retrieval-config",default="configs/retrieval.yaml")
    ap.add_argument("--split",choices=["smoke","val","test"],default="val")
    args=ap.parse_args()
    figures(Path(read_config(args.retrieval_config)["output"])/args.split)

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .check_morphology import output_path
from .extract import LABEL


def draw(path,cfg):
    dest=path/"figures"
    dest.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(dest/(name+".png"),dpi=300,bbox_inches="tight")
        plt.close(fig)
    run=json.loads((path/"run.json").read_text())
    models=list(run["cache"])
    df=pd.read_csv(path/"summary.csv")
    subset=df[df.model.isin(models)].query("mode=='image' and gain=='continuous'")
    main=subset.query("variant=='main'").set_index("model")
    save(main[["ndcg5","ndcg10"]].plot.bar(title="nDCG hình thái trong cùng lớp",rot=20).figure,"ndcg")
    if not run["smoke"]:
        semantic=pd.read_csv(Path(cfg["cache_root"])/"summary.csv").query("mode=='image'").set_index("model")
        fig,ax=plt.subplots()
        for model in models:
            x,y=semantic.at[model,"mAP"],main.at[model,"ndcg10"]
            ax.scatter(x,y); ax.annotate(model,(x,y))
        ax.set(xlabel="mAP theo loại u",ylabel="nDCG@10 hình thái",title="So sánh trên cùng Validation")
        save(fig,"semantic_morphology")
    classes=pd.read_csv(path/"classes.csv").query("variant=='main' and gain=='continuous' and mode=='image'")
    save(classes.pivot(index=LABEL,columns="model",values="ndcg10").plot.bar(rot=0,title="nDCG@10 theo loại u").figure,"classes")
    per=pd.read_csv(path/"per_query.csv").query("variant=='main' and gain=='continuous' and mode=='image'")
    save(per.pivot(index="query_id",columns="model",values="distance10").plot.box(rot=25,title="Khoảng cách trung bình Top-10 theo query").figure,"distances")
    save(subset.pivot(index="variant",columns="model",values="ndcg10").plot.bar(figsize=(11,5),rot=35,title="Độ nhạy theo đặc trưng").figure,"sensitivity")
    examples=pd.read_csv(path/"top5.csv")
    g,q=[pd.read_csv(path/f"{role}_features_0.csv").set_index("image_id") for role in ["gallery","query"]]
    for model in models:
        data=examples[examples.model==model]
        if data.empty:
            continue
        query=data.query_id.iloc[0]
        fig,axes=plt.subplots(1,6,figsize=(17,3))
        entries=[(query,q.loc[query],"Truy vấn")]+[(r.gallery_id,g.loc[r.gallery_id],
            f"#{r.rank} · cosine {r.cosine:.3f}\ngain {r.gain:.3f}") for r in data[data.query_id==query].itertuples()]
        for ax in axes:
            ax.axis("off")
        for ax,(id_,row,title) in zip(axes,entries):
            with Image.open(row.image_path) as image, Image.open(row.mask_path) as mask:
                ax.imshow(image,cmap="gray")
                ax.contour(np.array(mask)>0,levels=[.5],colors="orange",linewidths=.7)
            ax.set_title(f"{id_}\n{title}")
        fig.suptitle(f"{model} · đường bao chuẩn dùng để chấm điểm")
        save(fig,"top5_"+model)


if __name__=="__main__":
    draw(*output_path())

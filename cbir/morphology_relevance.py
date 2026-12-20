import numpy as np
from scipy.spatial.distance import pdist

from .extract import LABEL, PID

GROUPS = [["log_area"], ["eccentricity"], ["solidity", "circularity"]]
VARIANTS = ["main", "without_area", "without_eccentricity", "without_solidity",
            "without_circularity", "full_mask", "without_boundary", "double_area",
            "double_eccentricity", "double_boundary", "irregularity", "graded_20_80"]


def fit(frame, variant):
    if not frame.split.eq("train").all() or variant not in VARIANTS:
        raise ValueError("Expected Train rows and a declared variant")
    f = frame.loc[frame.valid]
    groups = [list(g) for g in GROUPS]
    if variant == "irregularity":
        groups[-1] = ["irregularity"]
    drop = variant.removeprefix("without_")
    median, scale, weight = {}, {}, {}
    for name, group in zip(["area","eccentricity","boundary"],groups):
        keep = [k for k in group if k != drop and drop != name and f[k].quantile(.75)>f[k].quantile(.25)]
        for k in keep:
            median[k] = float(f[k].median())
            scale[k] = float(f[k].quantile(.75)-f[k].quantile(.25))
            weight[k] = (2 if variant == "double_"+name else 1)/len(keep)
    if not weight:
        raise ValueError("All Train feature groups have zero IQR")
    total = sum(weight.values())
    model = dict(median=median, scale=scale, weights={k:w/total for k,w in weight.items()}, thresholds={})
    for cls, rows in f.groupby(LABEL):
        distances = pdist(transform(rows,model), metric="cityblock")
        i,j = np.triu_indices(len(rows),1)
        pids = rows[PID].to_numpy()
        eligible = distances[pids[i]!=pids[j]]
        if not len(eligible):
            raise ValueError(f"No between-patient Train pairs for {cls}")
        quantiles = [.2,.5,.8] if variant=="graded_20_80" else [.25,.5,.75]
        model["thresholds"][cls] = np.quantile(eligible,quantiles).tolist()
    return model


def transform(frame,model):
    return np.column_stack([(frame[k]-model["median"][k])*w/model["scale"][k]
                            for k,w in model["weights"].items()])


def gains(distance, thresholds, graded):
    return 3-np.searchsorted(thresholds,distance,side="left") if graded else np.exp(-distance)

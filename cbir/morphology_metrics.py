import numpy as np


def first_per_pid(order,pids):
    return order[np.sort(np.unique(pids[order],return_index=True)[1])]


def ideal_gains(gain,pids,diverse):
    if diverse:
        _,codes = np.unique(pids,return_inverse=True)
        best = np.full(int(codes.max())+1,-np.inf) if len(codes) else np.array([])
        np.maximum.at(best,codes,gain)
        gain = best
    return np.sort(gain)[::-1]


def metrics(prefix,distance,gain,ideal):
    """prefix may contain many random permutations, one per row."""
    prefix = np.atleast_2d(prefix)
    result = {}
    for k in [5,10]:
        n = min(len(ideal),k)
        w = 1/np.log2(np.arange(2,n+2))
        idcg = ideal[:n]@w
        ranks = prefix[:,:n]
        result[f"idcg{k}"] = idcg
        result[f"k{k}"] = n
        result[f"dcg{k}"] = (gain[ranks]*w).sum(axis=1)
        result[f"ndcg{k}"] = result[f"dcg{k}"]/idcg if idcg else np.full(len(prefix),np.nan)
        result[f"distance{k}"] = distance[ranks].mean(axis=1) if n else np.full(len(prefix),np.nan)
    return result

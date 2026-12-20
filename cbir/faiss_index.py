import faiss
import numpy as np


def search(index, q):
    scores, order = index.search(np.ascontiguousarray(q),index.ntotal)
    # Gallery rows are sorted by image_id, which breaks exact score ties.
    idx = np.lexsort((order,-scores),axis=1)
    return np.take_along_axis(scores,idx,1), np.take_along_axis(order,idx,1)


def verify(g,q,scores,order):
    ref=q @ g.T
    if not np.allclose(scores,np.take_along_axis(ref,order,1),atol=2e-5):
        raise ValueError("FAISS disagrees with NumPy")
    if np.any(np.diff(scores,axis=1)>0):
        raise ValueError("Unsorted scores")


def build(g):
    index=faiss.IndexFlatIP(g.shape[1])
    index.add(g)
    return index

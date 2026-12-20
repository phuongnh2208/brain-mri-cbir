"""Raster geometry of a ground-truth mask, used exclusively by the scorer."""
import cv2
import numpy as np


def perimeter(mask):
    a = np.pad(mask.astype(bool), 1)
    axial = (a[1:] != a[:-1]).sum() + (a[:, 1:] != a[:, :-1]).sum()
    diagonal = (a[1:, 1:] != a[:-1, :-1]).sum() + (a[1:, :-1] != a[:-1, 1:]).sum()
    return np.pi / 8 * (axial + diagonal / np.sqrt(2))


def measure(mask, full=False):
    qc = {"valid": False, "reason": "", "components": 0, "removed_fraction": np.nan}
    if mask.ndim != 2 or not (np.isin(mask, [0, 1]).all() or np.isin(mask, [0, 255]).all()):
        return {**qc, "reason": "not_binary_2d"}
    a = np.ascontiguousarray(mask != 0, dtype="uint8")
    n, labels, stats, _ = cv2.connectedComponentsWithStats(a, connectivity=8)
    qc["components"] = n - 1
    if n == 1:
        return {**qc, "reason": "empty"}
    total = a.sum()
    if n > 2 and not full:
        sizes = stats[1:, cv2.CC_STAT_AREA]
        tied = np.flatnonzero(sizes == sizes.max()) + 1
        first = labels.ravel()[np.isin(labels.ravel(), tied)][0]
        a = (labels == first).astype("uint8")
    y, x = np.where(a)
    qc["removed_fraction"] = 1 - len(x) / total
    qc["touches_edge"] = bool(a[0].any() or a[-1].any() or a[:,0].any() or a[:,-1].any())
    if len(x) < 3:
        return {**qc, "reason": "degenerate"}
    points = np.stack([x,y], axis=1).astype("int32")
    minor, major = np.linalg.eigvalsh(np.cov(points.T, bias=True))
    if minor <= 0 or major <= 0:
        return {**qc, "reason": "degenerate"}
    hull = np.zeros_like(a)
    cv2.fillConvexPoly(hull, cv2.convexHull(points), 1)
    p = perimeter(a)
    return {**qc, "valid": True, "log_area": np.log(len(x)/a.size),
            "eccentricity": np.sqrt(1-minor/major), "solidity": len(x)/hull.sum(),
            "circularity": 4*np.pi*len(x)/p**2, "irregularity": p/perimeter(hull)}

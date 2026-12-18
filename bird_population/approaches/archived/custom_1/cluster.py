"""Count individuals by clustering voice embeddings — the calibration-free route.

Every method has one free parameter; it is fitted on synthetic sets only
(train_counter.py), never on dev aviaries, so dev stays a clean test.
"""
from __future__ import annotations
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import HDBSCAN


def agglomerative(e: np.ndarray, thr: float) -> int:
    """Average-link on cosine distance, cut at thr."""
    if len(e) < 2:
        return len(e)
    return int(fcluster(linkage(pdist(e, "cosine"), "average"), thr, "distance").max())


def hdbscan(e: np.ndarray, min_size: int) -> int:
    """Density clusters + noise; each noise call counts as a singleton voice."""
    if len(e) <= min_size:
        return len(e)
    lab = HDBSCAN(min_cluster_size=max(2, int(min_size)), metric="euclidean").fit_predict(e)
    return int(lab.max() + 1 + (lab == -1).sum())


def eigengap(e: np.ndarray, sigma: float, k_max: int = 300) -> int:
    """Number of clusters from the largest gap in the normalised-Laplacian spectrum."""
    if len(e) < 3:
        return len(e)
    s = np.exp(-(1 - np.clip(e @ e.T, -1, 1)) / sigma)
    d = 1 / np.sqrt(s.sum(1))
    lam = np.sort(np.linalg.eigvalsh(np.eye(len(e)) - d[:, None] * s * d[None]))[:min(k_max, len(e) - 1) + 1]
    return int(np.argmax(np.diff(lam)) + 1)


METHODS = {"agglomerative": (agglomerative, np.linspace(0.1, 1.2, 23)),
           "hdbscan": (hdbscan, np.arange(2, 16)),
           "eigengap": (eigengap, np.geomspace(0.02, 1.0, 15))}

#!/usr/bin/env python3
"""WP-E-05: what the detection rate cannot show. A guidance-4 model was heard more often than real calls because its
calls are more typical, not more real (archive/results/metrics.csv); a single-species model on 1 200 calls may copy them.

    $PY metrics.py [--versions ... --out dir]   (after detect.py perch)
                                                 -> results/metrics.csv, results/memorisation.csv, results/metrics_calls.csv.gz

From the PERCH v2 output of the clean clips (work/det/perch/clean__<version>.npz), per version x species x source,
against the real calls with the same conditions (archive/metrics.py):
    fd         Frechet distance of the embeddings on the top-64 principal axes of both sets
    diversity  mean pairwise cosine distance, relative to the real set (1 = as varied as real)
    post_js    paired Jensen-Shannon divergence of the 92 zoo-species posteriors (predicted the counting error in the archive)
Memorisation: cosine similarity of each call to its nearest training call of the same species (PERCH embeddings of all
snippets, data/data_gen/perch_cache/emb.npy from archive/reference.py). The real test calls give the baseline: a version
that copies training calls sits above it. A thinned version (WP-F-09, multin100_s0_g2) is held against its own training calls.
"""
from __future__ import annotations
import argparse, os, re
from pathlib import Path
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # the scheduler books 8 threads for this step
    os.environ.setdefault(_v, "8")
import numpy as np, pandas as pd, torch
from scipy import linalg
import config as C
from train import table, thin

DET = C.WORK / "det/perch"


def js(p, q):
    m = (p + q) / 2
    kl = lambda a, b: (a * (np.log(a + 1e-12) - np.log(b + 1e-12))).sum(-1)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def fd(a, b, k: int = 64):
    c = np.vstack([a, b]); c = c - c.mean(0)
    V = np.linalg.svd(c, full_matrices=False)[2][:k]
    a, b = a @ V.T, b @ V.T
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca + cb - 2 * linalg.sqrtm(ca @ cb).real))


def cosdiv(e):
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    return float(1 - (e @ e.T)[np.triu_indices(len(e), 1)].mean())


def unit(e):
    e = np.asarray(e, np.float32)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def main(versions: list[str] | None = None, out: Path = C.RESULTS) -> None:
    ref = np.load(DET / "clean__real.npz")
    ref_row = {n: k for k, n in enumerate(ref["files"])}
    d = table()
    emb_all = np.load(C.INPUT / "perch_cache/emb.npy", mmap_mode="r")

    def train_set(t: pd.DataFrame, species) -> dict:
        return {s: torch.from_numpy(unit(emb_all[t.index[(t.split == "train") & (t.species == s)].to_numpy()])).cuda()
                for s in species}

    train = train_set(d, C.SPECIES)
    thinned = {}
    rows, mem, calls = [], [], []
    for p in sorted(DET.glob("clean__*.npz")):
        v = p.stem.split("__", 1)[1]
        if v == "bg_only" or (versions is not None and v not in versions and v != "real"):
            continue
        g = np.load(p)
        k = [ref_row[n] for n in g["files"]]                      # a version may hold only some species (WP-F-09)
        f = pd.Series(g["files"]).str.removesuffix(".wav")
        sp = f.str.split("__").str[0].to_numpy(); src = f.str.split("__").str[1].str.split("_").str[0].to_numpy()
        P = torch.softmax(torch.from_numpy(g["zoo"]).float(), 1).numpy()
        Q = torch.softmax(torch.from_numpy(ref["zoo"][k]).float(), 1).numpy()
        E, R = g["emb"].astype(np.float32), ref["emb"][k].astype(np.float32)
        th = re.search(r"n(\d+)_s(\d+)_", v)
        tr_v = train
        if th:
            key = int(th[1]), int(th[2])
            thinned.setdefault(key, train_set(thin(d, list(C.THIN), *key), C.THIN))
            tr_v = {**train, **thinned[key]}
        for s in C.SPECIES:
            for so in ("xc", "inat"):
                m = (sp == s) & (src == so)
                if not m.any():
                    continue
                nn = (torch.from_numpy(unit(E[m])).cuda() @ tr_v[s].T).amax(1).cpu().numpy()
                pj = js(P[m], Q[m])
                calls.append(pd.DataFrame(dict(version=v, name=f[m].to_numpy(), species=s, source=so, post_js=pj, nn=nn)))
                rows.append(dict(version=v, species=s, source=so, n=int(m.sum()), fd=fd(E[m], R[m]),
                                 diversity=cosdiv(E[m]) / cosdiv(R[m]), post_js=float(pj.mean())))
                mem.append(dict(version=v, species=s, source=so, nn_median=float(np.median(nn)),
                                nn_p95=float(np.quantile(nn, 0.95)), share_above_095=float((nn > 0.95).mean())))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(out / "metrics.csv", index=False)
    pd.concat(calls).to_csv(out / "metrics_calls.csv.gz", index=False)
    mm = pd.DataFrame(mem)
    base = mm[mm.version == "real"].set_index(["species", "source"]).nn_median
    mm["nn_median_minus_real"] = mm.nn_median - [base[(s, so)] for s, so in zip(mm.species, mm.source)]
    mm.round(4).to_csv(out / "memorisation.csv", index=False)
    print(pd.DataFrame(rows).query("source == 'xc'").pivot_table(index="species", columns="version", values="post_js").round(3).to_string())
    print(mm.query("source == 'xc'").pivot_table(index="species", columns="version", values="nn_median_minus_real").round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--versions", nargs="+", default=None, help="default: every version with Perch output; 'real' always counts")
    ap.add_argument("--out", type=Path, default=C.RESULTS)
    a = ap.parse_args()
    main(a.versions, a.out)

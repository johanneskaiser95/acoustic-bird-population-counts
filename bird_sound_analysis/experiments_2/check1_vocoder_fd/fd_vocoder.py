#!/usr/bin/env python3
"""Check 1 (post hoc, 2026-11-29): does the vocoder change FD and diversity of the generated calls, and does the
FD ranking of the generators (finding B2.4) survive?

Reads only existing Perch 2.0 outputs of the old repo (read-only, nothing there is executed):
    bird_population/data_gen/work/det/perch/clean__<version>.npz   (files, emb 1536-d, ...)
'clean' = the call at a fixed onset on a noise floor 60 dB below REF_RMS (data_gen/generate.py clips), not the
aviary background. Reference: the real Xeno-canto test calls (source 'xc'), unchanged, as in tab:ec-quality.

Two projections:
  (a) union: top-64 principal axes of real + generated, as data_gen/metrics.py fd() -> must reproduce tab:ec-quality
  (b) fixed: top-64 axes of the real calls of the species, centred on the real mean; same basis for every vocoder
Vocoder ceiling: the real calls' own spectrograms through the vocoder ('copy' versions) against the originals.
Bootstrap (fixed basis only, so the axes stay put): 2,000 draws over calls, paired by call name across real,
Griffin-Lim and vocoder sets; per draw the mean over 8 species x 3 seeds of FD(vocoder) - FD(Griffin-Lim).

    .venv/bin/python experiments_2/check1_vocoder_fd/fd_vocoder.py   -> experiments_2/check1_vocoder_fd/results/
"""
from __future__ import annotations
from pathlib import Path
import numpy as np, pandas as pd
from scipy import linalg, stats

DET = Path("/home/johannes/projects/bird_population/data_gen/work/det/perch")
OUT = Path(__file__).resolve().parent / "results"
SPECIES = ["flamingo", "hadada", "hoopoe", "house_sparrow", "oystercatcher", "quelea", "turtle_dove", "wigeon"]
ARMS = {"multi": "multi_species", "full": "one_each_conv", "multibudget": "multi_conv"}
VOC = {"gl": "", "vocos": "+vocos", "vocos2": "+vocos2", "bigvganft": "+bigvganft"}
COPY = {"gl": "copy_gl", "vocos": "copy+vocos", "vocos2": "copy+vocos2", "bigvganft": "copy+bigvganft"}
K, B = 64, 2000
# Flamingo eval MAE of variant-C counters, mean over ten counters (tab:ec-seeds), per generator and seed
EVAL = {("multi", 2): [78.15, 69.00, 66.65], ("multi", 1): [42.65, 48.75, 46.05],
        ("full", 1): [37.45, 31.15, 47.95], ("multibudget", 1): [27.45, 27.35, 29.70]}


def fd_proj(a, b):
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca + cb - 2 * linalg.sqrtm(ca @ cb).real))


def fd_batch(a, b):
    """FD for a batch of draws: a, b of shape (B, n, k); Tr sqrt(Ca Cb) via the symmetric form sqrt(Ca) Cb sqrt(Ca)"""
    ma, mb = a.mean(1), b.mean(1)
    a, b = a - ma[:, None], b - mb[:, None]
    n = a.shape[1]
    ca, cb = np.einsum("bni,bnj->bij", a, a) / (n - 1), np.einsum("bni,bnj->bij", b, b) / (n - 1)
    w, V = np.linalg.eigh(ca)
    sa = (V * np.sqrt(np.clip(w, 0, None))[:, None, :]) @ V.transpose(0, 2, 1)
    m = np.linalg.eigvalsh(sa @ cb @ sa)
    tr = np.sqrt(np.clip(m, 0, None)).sum(1)
    return ((ma - mb) ** 2).sum(1) + np.trace(ca, axis1=1, axis2=2) + np.trace(cb, axis1=1, axis2=2) - 2 * tr


def fd_union(a, b):
    c = np.vstack([a, b]); c = c - c.mean(0)
    V = np.linalg.svd(c, full_matrices=False)[2][:K]
    return fd_proj(a @ V.T, b @ V.T)


def cosdiv(e):
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    return float(1 - (e @ e.T)[np.triu_indices(len(e), 1)].mean())


def load(version):
    g = np.load(DET / f"clean__{version}.npz")
    f = pd.Series(g["files"]).str.removesuffix(".wav")
    return dict(zip(f, g["emb"].astype(np.float64)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    real = load("real")
    names = {s: sorted(n for n in real if n.startswith(s + "__xc_")) for s in SPECIES}
    R = {s: np.stack([real[n] for n in names[s]]) for s in SPECIES}
    mu = {s: R[s].mean(0) for s in SPECIES}
    basis = {s: np.linalg.svd(R[s] - mu[s], full_matrices=False)[2][:K] for s in SPECIES}
    Rp = {s: (R[s] - mu[s]) @ basis[s].T for s in SPECIES}

    versions = [("real_through_vocoder", "copy", None, None, voc, COPY[voc]) for voc in VOC]
    for arm in ARMS:
        for g in (1, 2):
            for seed in (0, 1, 2):
                for voc, suf in VOC.items():
                    v = f"{arm}_s{seed}_g{g}{suf}"
                    if (DET / f"clean__{v}.npz").exists():
                        versions.append(("generated", arm, g, seed, voc, v))

    rows, emb = [], {}
    for kind, arm, g, seed, voc, v in versions:
        E = load(v)
        for s in SPECIES:
            X = np.stack([E[n] for n in names[s]])          # paired with R[s] by call name
            emb[(v, s)] = X
            rows.append(dict(kind=kind, arm=ARMS.get(arm, arm), arm_code=arm, g=g, seed=seed, vocoder=voc,
                             version=v, species=s, n=len(X), fd_union=fd_union(X, R[s]),
                             fd_fixed=fd_proj((X - mu[s]) @ basis[s].T, Rp[s]), diversity=cosdiv(X) / cosdiv(R[s])))
    d = pd.DataFrame(rows)
    d.round(4).to_csv(OUT / "per_species.csv", index=False)

    # reproduction check against tab:ec-quality (Griffin-Lim, union basis, mean over species and seeds)
    gen = d[d.kind == "generated"]
    tab = gen.groupby(["arm", "g", "vocoder"])[["fd_union", "fd_fixed", "diversity"]].mean().round(3)
    tab.to_csv(OUT / "table_by_vocoder.csv")
    ref = {("multi_species", 1): (3.93, 0.924), ("multi_species", 2): (4.67, 0.836), ("one_each_conv", 1): (3.63, 0.896),
           ("one_each_conv", 2): (4.42, 0.919), ("multi_conv", 1): (3.07, 0.951), ("multi_conv", 2): (3.77, 0.918)}
    for (arm, g), (fdv, dv) in ref.items():
        r = tab.loc[(arm, g, "gl")]
        assert abs(r.fd_union - fdv) < 0.006 and abs(r.diversity - dv) < 0.0011, (arm, g, r.to_dict())
    ceil = d[d.kind == "real_through_vocoder"].groupby("vocoder")[["fd_union", "fd_fixed", "diversity"]].mean().round(3)
    ceil.to_csv(OUT / "vocoder_ceiling.csv")

    # generator share: FD(generated through vocoder) - FD(real through the same vocoder), fixed basis
    c_fix = d[d.kind == "real_through_vocoder"].set_index(["vocoder", "species"]).fd_fixed
    gen = gen.assign(fd_fixed_minus_ceiling=[f - c_fix[(v, s)] for f, v, s in zip(gen.fd_fixed, gen.vocoder, gen.species)])
    gen.groupby(["arm", "g", "vocoder"]).fd_fixed_minus_ceiling.mean().round(3).to_csv(OUT / "generator_share.csv")

    # paired bootstrap over calls: mean over species x seeds of FD(vocoder) - FD(gl), fixed basis
    rng = np.random.default_rng(0)
    boot = []
    for arm in ("multi", "full"):
        for g in (1, 2):
            for voc in ("vocos", "vocos2", "bigvganft"):
                diffs = np.zeros(B)
                point = []
                for s in SPECIES:
                    n = len(names[s])
                    idx = rng.integers(0, n, (B, n))
                    for seed in (0, 1, 2):
                        a = (emb[(f"{arm}_s{seed}_g{g}{VOC[voc]}", s)] - mu[s]) @ basis[s].T
                        b = (emb[(f"{arm}_s{seed}_g{g}", s)] - mu[s]) @ basis[s].T
                        point.append(fd_proj(a, Rp[s]) - fd_proj(b, Rp[s]))
                        for c0 in range(0, B, 250):
                            i = idx[c0:c0 + 250]
                            diffs[c0:c0 + 250] += fd_batch(a[i], Rp[s][i]) - fd_batch(b[i], Rp[s][i])
                diffs /= len(SPECIES) * 3
                boot.append(dict(arm=ARMS[arm], g=g, vocoder=voc, diff_vs_gl=np.mean(point),
                                 lo=np.quantile(diffs, 0.025), hi=np.quantile(diffs, 0.975)))
                print(boot[-1], flush=True)
    pd.DataFrame(boot).round(3).to_csv(OUT / "bootstrap_vs_gl.csv", index=False)

    # ranking per vocoder and Spearman against the flamingo eval error (descriptive: counters saw Griffin-Lim only)
    per_seed = gen.groupby(["arm_code", "g", "seed", "vocoder"])[["fd_union", "fd_fixed", "diversity"]].mean()
    sp = []
    for voc in VOC:
        for keys in ([k for k in EVAL if k[0] != "multibudget"], list(EVAL)):
            if voc != "gl" and ("multibudget", 1) in keys:
                continue
            x = {m: [per_seed.loc[(a, g, s, voc), m] for a, g in keys for s in (0, 1, 2)] for m in per_seed.columns}
            y = [e for k in keys for e in EVAL[k]]
            sp.append(dict(vocoder=voc, generators=len(y), **{f"spearman_{m}": stats.spearmanr(x[m], y)[0] for m in x}))
    pd.DataFrame(sp).round(3).to_csv(OUT / "spearman.csv", index=False)
    print(tab.to_string()); print(ceil.to_string()); print(pd.DataFrame(sp).round(3).to_string())


if __name__ == "__main__":
    main()

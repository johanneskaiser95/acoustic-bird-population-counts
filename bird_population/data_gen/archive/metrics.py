#!/usr/bin/env python3
"""Generator metrics without the downstream task, to test which of them predicts it (the WING paper's second
question: MCD and friends did not, a posteriorgram distance did).

    $PY metrics.py embed      PERCH v2 embedding (1536) + logits of the 92 zoo species in ARIA's PERCH mapping, for every clean detector
                              clip (detect.py build)            -> data/data_gen/metrics/<version>.npz
    $PY metrics.py score                                        -> results/metrics.csv

per version x species x source, against the real calls with the same conditions:
    spec_l1   paired mean |log-spectrogram difference| over the call frames      (the MCD role, intrusive)
    post_js   paired Jensen-Shannon divergence of the PERCH zoo-species (92) posteriors (the PPG-D role: a
              "bird posteriorgram" distance, one 5 s window per call)
    fd        Frechet distance of PERCH embeddings (top-64 principal axes), real vs generated (FAD-style)
    diversity mean pairwise cosine distance of the generated embeddings / the same for real
    perch_top1 PERCH's best zoo species = the target
"""
from __future__ import annotations
import argparse, json, os
import numpy as np, pandas as pd, soundfile as sf, torch
from scipy import linalg
import config as C, spec as S

OUT = C.WORK / "metrics"
DET = C.WORK / "detect/clean"


def embed() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from perch_hoplite.zoo import model_configs
    import tensorflow as tf
    model = model_configs.load_model_by_name("perch_v2_gpu" if tf.config.list_physical_devices("GPU") else "perch_v2_cpu")
    mp = json.loads((C.BASE / "models/perch_v2_zoo_species_mapping.json").read_text())
    idx = np.array(list(mp.values()))
    names = [k.split("_", 1)[1] for k in mp]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "zoo_species.json").write_text(json.dumps(names))
    for v in sorted(DET.iterdir()):
        o = OUT / f"{v.name}.npz"
        if o.exists():
            continue
        files = sorted(v.glob("*.wav"))
        E, L = [], []
        for k in range(0, len(files), 32):
            x = np.stack([np.pad(sf.read(f, dtype="float32")[0], (0, 5 * C.SR))[:5 * C.SR] for f in files[k:k + 32]])
            out = model.batch_embed(x[:, None, :]) if hasattr(model, "batch_embed") else None
            if out is None:
                outs = [model.embed(a) for a in x]
                E += [np.asarray(q.embeddings).reshape(-1, 1536).mean(0) for q in outs]
                L += [np.asarray(q.logits["label"]).reshape(-1, np.asarray(q.logits["label"]).shape[-1]).mean(0)[idx] for q in outs]
            else:
                E += list(np.asarray(out.embeddings).reshape(len(x), -1, 1536).mean(1))
                lg = np.asarray(out.logits["label"])
                L += list(lg.reshape(len(x), -1, lg.shape[-1]).mean(1)[:, idx])
        np.savez(o, files=np.array([f.name for f in files]), emb=np.stack(E), logits=np.stack(L))
        print(f"  {v.name}: {len(files)}", flush=True)


def js(p, q):
    m = (p + q) / 2
    kl = lambda a, b: (a * (np.log(a + 1e-12) - np.log(b + 1e-12))).sum(-1)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def fd(a, b, k: int = 64):
    """in the top-k principal axes of both sets: with 112-300 calls per set the 1536-d covariance is singular"""
    c = np.vstack([a, b]); c = c - c.mean(0)
    V = np.linalg.svd(c, full_matrices=False)[2][:k]
    a, b = a @ V.T, b @ V.T
    mu, mv = a.mean(0), b.mean(0)
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    s = linalg.sqrtm(ca @ cb)
    return float(((mu - mv) ** 2).sum() + np.trace(ca + cb - 2 * s.real))


def cosdiv(e):
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    s = e @ e.T
    return float(1 - s[np.triu_indices(len(e), 1)].mean())


def spec_l1(version: str, files) -> np.ndarray:
    """paired: generated vs real call, log spectrogram over the real call's frames"""
    cond = pd.read_csv(C.WORK / "gen/test/conditions.csv")
    out = []
    for f in files:
        sp, stem = f[:-4].split("__")
        a = sf.read(C.WORK / "gen/test" / version / sp / f"{stem}.wav", dtype="float32")[0]
        b = sf.read(C.WORK / "gen/test/real" / sp / f"{stem}.wav", dtype="float32")[0]
        n = min(len(a), len(b), C.CANVAS)
        x = torch.zeros(2, C.CANVAS); x[0, :n] = torch.from_numpy(a[:n]); x[1, :n] = torch.from_numpy(b[:n])
        s = S.to_spec(x)[:, 0, :, : max(1, n // C.HOP)]
        out.append(float((s[0] - s[1]).abs().mean()))
    return np.array(out)


def score() -> pd.DataFrame:
    zoo = json.loads((OUT / "zoo_species.json").read_text())
    ref = np.load(OUT / "real.npz")
    rows = []
    for p in sorted(OUT.glob("*.npz")):
        v = p.stem; g = np.load(p)
        assert (g["files"] == ref["files"]).all()
        f = g["files"]
        sp = np.array([x.split("__")[0] for x in f]); src = np.array(["inat" if "__inat" in x else "xc" for x in f])
        P = torch.softmax(torch.from_numpy(g["logits"]), 1).numpy(); Q = torch.softmax(torch.from_numpy(ref["logits"]), 1).numpy()
        l1 = spec_l1(v, f) if v != "real" else np.zeros(len(f))
        for s in C.TARGET:
            for so in ("xc", "inat"):
                m = (sp == s) & (src == so)
                if not m.any():
                    continue
                rows.append(dict(version=v, species=s, source=so, n=int(m.sum()), spec_l1=l1[m].mean(),
                                 post_js=js(P[m], Q[m]).mean(), fd=fd(g["emb"][m], ref["emb"][m]),
                                 diversity=cosdiv(g["emb"][m]) / cosdiv(ref["emb"][m]),
                                 perch_top1=float(np.mean([zoo[i] == C.SPECIES[s] for i in g["logits"][m].argmax(1)]))))
    r = pd.DataFrame(rows).round(4)
    r.to_csv(C.RESULTS / "metrics.csv", index=False)
    print(r.to_string(index=False))
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["embed", "score"])
    {"embed": embed, "score": score}[ap.parse_args().step]()

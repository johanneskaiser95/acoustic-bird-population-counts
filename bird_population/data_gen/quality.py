#!/usr/bin/env python3
"""WP-V-07 / V-09: what FD and diversity cannot separate, and a second embedding space.

    $PY quality.py birdnet_emb [--versions ...]   BirdNET-2.4 embeddings (1024, global average pool; McGinn et al. 2023) of the
                                                  clean clips -> work/det/birdnet_emb/clean__<version>.npz            [CPU]
    $PY quality.py prdc                           precision / recall (Kynkaanniemi et al. 2019), density / coverage (Naeem et al.
                                                  2020), k = 5, and FD / FD-infinity (Chong & Forsyth 2020, as recommended for
                                                  FAD by Gui et al. 2024) in the Perch and the BirdNET space  -> results/prdc.csv
    $PY quality.py acoustic                       active duration, peak frequency and its slope, centroid, bandwidth of every
                                                  call; Wasserstein distance to the real calls in units of the real SD
                                                  -> results/acoustic.csv
    $PY quality.py copysyn --versions copy_gl copy+vocos ...   signal measures of copy synthesis against the real call
                                                  (WP-V-04) -> results/vocoder_copy.csv
    $SA quality.py umap                           UMAP of the Perch embeddings, 3 species -> results/umap.pdf (vocoder venv)
    $PY quality.py fidelity --versions ... --out dir   how closely a call follows its condition (WP-F-07), see fidelity()
    --out dir writes prdc, copysyn and fidelity there instead of results/; --workers sets the process count.

Reference set everywhere: the real calls of the same species and source, i.e. the calls whose conditions the generator got.
The BirdNET model is the rewritten ZooCustom tflite of approaches/archived/diarization_try (its GAP output equals the global
BirdNET 2.4 GAP to 4.5e-6, and it needs no preserve_all_tensors: see memory notes on the 2026-10-06 OOM crash).
"""
from __future__ import annotations
import argparse, os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # many processes, one BLAS thread each:
    os.environ.setdefault(_v, "1")                                          # 32 threads per process thrashed (prdc, 2026-10-26)
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import multiprocessing as mp
import numpy as np, pandas as pd, soundfile as sf
import config as C

DET = C.WORK / "det"
CLIPS = C.WORK / "clips/clean"
ZOO = C.ROOT / "approaches/archived/diarization_try/models/zoo_gap_head.tflite"
SP = list(C.SPECIES)
K = 5


def versions_default() -> list[str]:
    v = ["copy_gl", "t2a_a", "t2a_b"]
    for arm in ("multi", "match", "full"):
        v += [f"{arm}_s{s}_g2" for s in C.SEEDS]
    for arm in ("multi", "full"):
        v += [f"{arm}_s{s}_g1" for s in C.SEEDS]
    return v


# ---------------------------------------------------------------- BirdNET embeddings
def _embed_dir(v: str) -> str:
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    from scipy.signal import resample_poly
    import tensorflow as tf
    it = tf.lite.Interpreter(model_path=str(ZOO), num_threads=2)
    inp = it.get_input_details()[0]["index"]
    B = 8
    it.resize_tensor_input(inp, [B, 144_000]); it.allocate_tensors()
    gap = [o["index"] for o in it.get_output_details() if o["shape"][-1] == 1024][0]
    files = sorted((CLIPS / v).glob("*.wav"))
    E = []
    for k in range(0, len(files), B):
        x = np.zeros((B, 144_000), np.float32)
        for j, f in enumerate(files[k:k + B]):
            y = resample_poly(sf.read(f, dtype="float32")[0], 3, 2).astype(np.float32)[:144_000]
            x[j, :len(y)] = y
        it.set_tensor(inp, x); it.invoke()
        E.append(it.get_tensor(gap)[:len(files[k:k + B])].copy())
    (DET / "birdnet_emb").mkdir(parents=True, exist_ok=True)
    np.savez(DET / "birdnet_emb" / f"clean__{v}.npz", files=np.array([f.name for f in files]), emb=np.concatenate(E).astype(np.float16))
    return v


def birdnet_emb(versions: list[str], workers: int = 12) -> None:
    todo = [v for v in ["real", *versions] if not (DET / "birdnet_emb" / f"clean__{v}.npz").exists()]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:   # spawn: no inherited caches
        for v in pool.map(_embed_dir, todo):
            print(f"  birdnet_emb {v}", flush=True)


# ---------------------------------------------------------------- precision/recall, density/coverage, FD-infinity
def unit(e):
    e = np.asarray(e, np.float64)
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def prdc_one(real: np.ndarray, fake: np.ndarray, k: int = K) -> dict:
    from scipy.spatial.distance import cdist
    d_rr, d_ff, d_rf = cdist(real, real), cdist(fake, fake), cdist(real, fake)   # d_rf: (R, F)
    r_real = np.sort(d_rr, 1)[:, k]                                             # k-th neighbour (index 0 = self)
    r_fake = np.sort(d_ff, 1)[:, k]
    inside = d_rf <= r_real[:, None]                                            # fake j inside the ball of real i
    return dict(precision=float(inside.any(0).mean()), recall=float((d_rf <= r_fake[None]).any(1).mean()),
                density=float(inside.sum(0).mean() / k), coverage=float((d_rf.min(1) <= r_real).mean()))


def fd(a, b, k: int = 64) -> float:
    from scipy import linalg
    c = np.vstack([a, b]); c = c - c.mean(0)
    V = np.linalg.svd(c, full_matrices=False)[2][:k]
    a, b = a @ V.T, b @ V.T
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca + cb - 2 * linalg.sqrtm(ca @ cb).real))


def _fd_proj(a, b) -> float:
    from scipy import linalg
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca + cb - 2 * linalg.sqrtm(ca @ cb).real))


def fd_inf(real, fake, rng, k: int = 32) -> float:
    """FD at 5 subset sizes (60-100 % of the calls, 5 draws each), linear in 1/N, extrapolated to N -> infinity.
    The k = 32 principal axes come once from both full sets (subsets go down to ~65 calls for the quelea, which a 64-axis
    covariance would not support)"""
    c = np.vstack([real, fake]); V = np.linalg.svd(c - c.mean(0), full_matrices=False)[2][:k]
    real, fake = real @ V.T, fake @ V.T
    n = min(len(real), len(fake))
    xs, ys = [], []
    for frac in (0.6, 0.7, 0.8, 0.9, 1.0):
        m = int(frac * n)
        for _ in range(5 if frac < 1 else 1):
            i = rng.choice(len(real), m, replace=False); j = rng.choice(len(fake), m, replace=False)
            xs.append(1 / m); ys.append(_fd_proj(real[i], fake[j]))
    slope, icpt = np.polyfit(xs, ys, 1)
    return float(icpt)


def load_emb(space: str, v: str):
    if space == "perch":
        z = np.load(DET / "perch" / f"clean__{v}.npz")
    else:
        z = np.load(DET / "birdnet_emb" / f"clean__{v}.npz")
    return pd.Series(z["files"]).str.removesuffix(".wav").to_numpy(), z["emb"].astype(np.float32)


def _prdc_version(job) -> list[dict]:
    space, v = job
    fr, er = load_emb(space, "real")
    try:
        fv, ev = load_emb(space, v)
    except FileNotFoundError:
        return []
    k = pd.Series(np.arange(len(fr)), index=fr)[fv].to_numpy()    # a version may hold only some species (WP-F-09)
    er = er[k]
    rng, rows = np.random.default_rng(0), []
    sp = np.array([f.split("__")[0] for f in fv]); src = np.array([f.split("__")[1].split("_")[0] for f in fv])
    for s in SP:
        for so in ("xc", "inat"):
            m = (sp == s) & (src == so)
            if m.sum() < 20:
                continue
            a, b = unit(er[m]), unit(ev[m])
            rows.append(dict(space=space, version=v, species=s, source=so, n=int(m.sum()), **prdc_one(a, b),
                             fd=fd(a, b), fd_inf=fd_inf(a, b, rng)))
    return rows


def prdc(versions: list[str], workers: int = 12, out=C.RESULTS) -> pd.DataFrame:
    jobs = [(space, v) for space in ("perch", "birdnet") for v in versions]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:   # one BLAS thread each (see main)
        rows = [r for rs in pool.map(_prdc_version, jobs) for r in rs]
    r = pd.DataFrame(rows).round(4)
    r.to_csv(out / "prdc.csv", index=False)
    return r


# ---------------------------------------------------------------- acoustic features
FREQS = np.fft.rfftfreq(C.N_FFT, 1 / C.SR)[1:C.F_BINS + 1]


def describe(y: np.ndarray) -> dict:
    """as archive/prepare.py (which defined voice and call types), plus active duration and centroid"""
    w = np.hanning(C.N_FFT)
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(y, C.N_FFT // 2), C.N_FFT)[::C.HOP] * w
    m = np.abs(np.fft.rfft(fr, axis=1))[:, 1:C.F_BINS + 1]
    e = m.sum(1)
    loud = e > e.max() * 0.1
    mm = m[loud]; p = mm / mm.sum(1, keepdims=True)
    cen = (p * FREQS).sum(1)
    bw = np.sqrt((p * (FREQS - cen[:, None]) ** 2).sum(1))
    peak = FREQS[mm.argmax(1)]
    slope = np.polyfit(np.linspace(0, 1, len(peak)), np.log(peak), 1)[0] if len(peak) > 2 else 0.0
    return dict(active_s=loud.sum() * C.HOP / C.SR, peak_hz=float(np.median(peak)), peak_slope=float(slope),
                centroid_hz=float(np.median(cen)), bandwidth_hz=float(np.median(bw)))


def _features(v: str) -> pd.DataFrame:
    rows = []
    for f in sorted((C.WORK / "gen" / v).rglob("*.wav")):
        rows.append(dict(version=v, species=f.parent.name, name=f"{f.parent.name}__{f.stem}", **describe(sf.read(f, dtype="float32")[0])))
    return pd.DataFrame(rows)


def acoustic(versions: list[str], workers: int = 12) -> pd.DataFrame:
    from scipy.stats import wasserstein_distance
    with ProcessPoolExecutor(workers) as pool:
        feats = pd.concat(list(pool.map(_features, ["real", *versions])))
    feats.to_csv(C.RESULTS / "acoustic_calls.csv.gz", index=False)
    cols = ["active_s", "peak_hz", "peak_slope", "centroid_hz", "bandwidth_hz"]
    real = feats[feats.version == "real"]
    rows = []
    for (v, s), g in feats[feats.version != "real"].groupby(["version", "species"]):
        r = real[real.species == s]
        rows.append(dict(version=v, species=s, **{c: wasserstein_distance(g[c], r[c]) / (r[c].std() + 1e-12) for c in cols}))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(C.RESULTS / "acoustic.csv", index=False)
    return out


# ---------------------------------------------------------------- copy synthesis (WP-V-04)
RES = ((256, 64), (512, 128), (1024, 256))


def _stft(y, n, h):
    w = np.hanning(n)
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(y, n // 2), n)[::h] * w
    return np.abs(np.fft.rfft(fr, axis=1)) + 1e-7


def _copy_one(args) -> dict:
    v, sp, stem = args
    r = sf.read(C.WORK / "gen/real" / sp / f"{stem}.wav", dtype="float32")[0]
    g = sf.read(C.WORK / "gen" / v / sp / f"{stem}.wav", dtype="float32")[0]
    n = min(len(r), len(g)); r, g = r[:n], g[:n]
    out = dict(version=v, species=sp, name=f"{sp}__{stem}")
    sc, lm = [], []
    for nf, hp in RES:
        a, b = _stft(r, nf, hp), _stft(g, nf, hp)
        sc.append(np.linalg.norm(a - b) / np.linalg.norm(a)); lm.append(np.mean(np.abs(np.log(a) - np.log(b))))
    out["spectral_convergence"], out["log_stft_l1"] = float(np.mean(sc)), float(np.mean(lm))
    a, b = _stft(r, C.N_FFT, C.HOP) ** 2, _stft(g, C.N_FFT, C.HOP) ** 2
    loud = a.sum(1) > a.sum(1).max() * 0.01
    out["lsd_db"] = float(np.mean(np.sqrt(np.mean((10 * np.log10(a[loud]) - 10 * np.log10(b[loud])) ** 2, 1))))
    dr, dg = describe(r), describe(g)
    for k in ("peak_hz", "centroid_hz", "bandwidth_hz"):
        out[f"abs_err_{k}"] = abs(dr[k] - dg[k])
    return out


def copysyn(versions: list[str], workers: int = 12, res=C.RESULTS) -> pd.DataFrame:
    """real call -> our spectrogram -> vocoder, against the real call: signal measures per call -> results/vocoder_copy.csv"""
    jobs = [(v, f.parent.name, f.stem) for v in versions for f in sorted((C.WORK / "gen" / v).rglob("*.wav"))]
    with ProcessPoolExecutor(workers) as pool:
        calls = pd.DataFrame(list(pool.map(_copy_one, jobs, chunksize=64)))
    calls.to_csv(res / "vocoder_copy_calls.csv.gz", index=False)
    cols = [c for c in calls.columns if c not in ("version", "species", "name")]
    out = calls.groupby(["version", "species"])[cols].mean().reset_index()
    out = pd.concat([out, calls.groupby("version")[cols].mean().reset_index().assign(species="all")]).round(4)
    out.to_csv(res / "vocoder_copy.csv", index=False)
    print(out[out.species == "all"].to_string(index=False))
    return out


# ---------------------------------------------------------------- fidelity to the condition (WP-F-07)
def voice_shape(y: np.ndarray) -> tuple[float, float, np.ndarray]:
    """voice and the 34-d shape vector exactly as archive/prepare.py, on a call padded to the canvas as there (a shape entry is
    the active share of the canvas)"""
    y = np.pad(y[:C.CANVAS], (0, max(0, C.CANVAS - len(y))))
    w = np.hanning(C.N_FFT)
    fr = np.lib.stride_tricks.sliding_window_view(np.pad(y, C.N_FFT // 2), C.N_FFT)[::C.HOP] * w
    m = np.abs(np.fft.rfft(fr, axis=1))[:, 1:C.F_BINS + 1]
    e = m.sum(1)
    loud = e > e.max() * 0.1
    mm = m[loud]; p = mm / mm.sum(1, keepdims=True)
    cen = (p * FREQS).sum(1)
    bw = np.sqrt((p * (FREQS - cen[:, None]) ** 2).sum(1))
    peak = FREQS[mm.argmax(1)]
    bands = np.log(mm.mean(0).reshape(32, -1).mean(1) + 1e-6)
    slope = np.polyfit(np.linspace(0, 1, len(peak)), np.log(peak), 1)[0] if len(peak) > 2 else 0.0
    return float(np.median(peak)), float(np.median(bw)), np.r_[bands - bands.mean(), slope, loud.mean()].astype(np.float32)


def _train_shapes(idx: np.ndarray) -> np.ndarray:
    w = np.load(C.INPUT / "waves.npy", mmap_mode="r")
    return np.stack([voice_shape(w[i].astype(np.float32) / 32767)[2] for i in idx])


def _measure(f) -> tuple:
    v, sp, stem = f
    y = sf.read(C.WORK / "gen" / v / sp / f"{stem}.wav", dtype="float32")[0]
    return (v, f"{sp}__{stem}", *voice_shape(y))


def fidelity(versions: list[str], workers: int, out) -> pd.DataFrame:
    """per version x species x source: slope of the measured log voice_f / voice_bw on the conditioned one (1 = follows it,
    > 1 = exaggerates it), and how often a call lands in its conditioned call type. Call types: nearest centroid of the training
    calls of each type, which is k-means' own assignment rule, so the stored labels need no refit. The real calls give the
    ceiling of the measure (they carry their own conditions)."""
    from train import table
    d = table()
    cond = pd.read_csv(C.RESULTS / "conditions.csv").set_index("name")
    centroids = {}
    with ProcessPoolExecutor(workers) as pool:
        for s in SP:
            t = d[(d.species == s) & (d.split == "train")]
            chunks = np.array_split(t.index.to_numpy(), workers * 4)
            sh = np.concatenate(list(pool.map(_train_shapes, chunks)))
            lab = t.call_type.to_numpy()
            centroids[s] = np.stack([sh[lab == k].mean(0) if (lab == k).any() else np.full(sh.shape[1], np.inf) for k in range(C.N_TYPES)])
        jobs = [(v, f.parent.name, f.stem) for v in ["real", *versions] for f in sorted((C.WORK / "gen" / v).rglob("*.wav"))]
        got = list(pool.map(_measure, jobs, chunksize=64))
    rows = []
    for v, name, vf, vb, sh in got:
        s = name.split("__")[0]
        rows.append(dict(version=v, name=name, species=s, source=name.split("__")[1].split("_")[0], voice_f=vf, voice_bw=vb,
                         call_type=int(np.linalg.norm(centroids[s] - sh, axis=1).argmin())))
    calls = pd.DataFrame(rows)
    calls = calls.join(cond[["voice_f", "voice_bw", "call_type"]].add_prefix("cond_"), on="name")
    out.mkdir(parents=True, exist_ok=True)
    calls.round(3).to_csv(out / "fidelity_calls.csv.gz", index=False)
    tab = []
    for (v, s, so), g in calls.groupby(["version", "species", "source"]):
        row = dict(version=v, species=s, source=so, n=len(g), type_acc=float((g.call_type == g.cond_call_type).mean()),
                   type_chance=float((g.cond_call_type.value_counts(normalize=True) ** 2).sum()))
        for c in ("voice_f", "voice_bw"):
            x, y = np.log(g[f"cond_{c}"]), np.log(g[c])
            ok = np.isfinite(y)                                          # a silent call has no voice
            row[f"slope_{c}"], row[f"r_{c}"] = float(np.polyfit(x[ok], y[ok], 1)[0]), float(np.corrcoef(x[ok], y[ok])[0, 1])
        tab.append(row)
    tab = pd.DataFrame(tab)
    tab.round(4).to_csv(out / "fidelity.csv", index=False)
    cols = ["type_acc", "slope_voice_f", "slope_voice_bw", "r_voice_f", "r_voice_bw"]
    per_seed = tab[tab.source == "xc"].groupby("version")[cols].mean().reset_index()     # mean over species, then over seeds
    per_seed["group"] = per_seed.version.str.replace(r"_s\d_", "_", regex=True)
    s = per_seed.groupby("group")[cols].agg(["mean", "std"])
    s.columns = [f"{a}_{'seed_sd' if b == 'std' else b}" for a, b in s.columns]
    s.round(4).to_csv(out / "fidelity_summary.csv")
    print(s.round(3).to_string())
    return tab


# ---------------------------------------------------------------- UMAP (vocoder venv: umap-learn)
def umap_fig() -> None:
    import umap, matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = {"real": ("real calls", "#1f1f1e"), "multi_s0_g2": ("multi, g=2", "#7a7a74"), "full_s0_g2": ("full, g=2", "#eb6834"),
            "full_s0_g1": ("full, g=1", "#2a78d6"), "t2a_a": ("Stable Audio 3", "#c2306a")}
    species = ("flamingo", "hadada", "quelea")
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.5))
    coords = []
    for ax, s in zip(axes, species):
        X, lab = [], []
        for v in show:
            f, e = load_emb("perch", v)
            m = np.array([x.startswith(f"{s}__xc") for x in f])
            X.append(unit(e[m])); lab += [v] * int(m.sum())
        Y = umap.UMAP(n_neighbors=15, min_dist=0.2, random_state=0).fit_transform(np.vstack(X))
        lab = np.array(lab)
        coords.append(pd.DataFrame(dict(species=s, version=lab, x=Y[:, 0], y=Y[:, 1])))
        for v, (name, col) in show.items():
            ax.scatter(*Y[lab == v].T, s=3, c=col, label=name, alpha=0.6, linewidths=0)
        ax.set_title(s.replace("_", " "), fontsize=8, loc="left"); ax.set_xticks([]); ax.set_yticks([])
        for sp_ in ax.spines.values():
            sp_.set_color("#cfcec8")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7, ncol=5, loc="upper center", markerscale=3)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(C.RESULTS / "umap.pdf"); fig.savefig(C.RESULTS / "umap.png", dpi=150)
    pd.concat(coords).round(4).to_csv(C.RESULTS / "umap_coords.csv", index=False)       # the paper redraws from these


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["birdnet_emb", "prdc", "acoustic", "copysyn", "umap", "fidelity"])
    ap.add_argument("--versions", nargs="+", default=None)
    ap.add_argument("--out", type=Path, default=C.RESULTS)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    v = a.versions or versions_default()
    a.out.mkdir(parents=True, exist_ok=True)
    {"birdnet_emb": lambda: birdnet_emb(v, a.workers), "prdc": lambda: prdc(v, a.workers, a.out), "acoustic": lambda: acoustic(v, a.workers),
     "copysyn": lambda: copysyn(a.versions or ["copy_gl"], a.workers, a.out), "umap": umap_fig,
     "fidelity": lambda: fidelity(v, a.workers, a.out)}[a.step]()

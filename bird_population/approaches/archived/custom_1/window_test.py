#!/usr/bin/env python3
"""WP-K-108: does custom_1 count voices or windows? Dev only, pre-registered in the WP.

The frozen method (agglomerative, WP-505) counts 10 / 6 on 159 / 118 dev windows and 2 / 4 on
~40 eval windows. If it counts voices, the estimate must plateau once every bird is heard and
beat encoders that cannot know voices. So: same window subsamples (m = 10 .. all) through the
trained encoders and three null models, each with its own threshold from the same synthetic
val sets (WP-402 rule), so no null model loses just by a badly placed threshold.

    ./window_test.py embed   -> results/hadada/window_test/emb.npz   (dev windows + rebuilt val sets, GPU)
    ./window_test.py run     -> results/hadada/window_test.csv, window_test_criteria.json, window_test.pdf/.png
"""
from __future__ import annotations
import argparse, json, sys, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
import config as C

SP = "hadada"
OUT = C.RESULTS / SP
WT = OUT / "window_test"
DEV_AV = {"dev_aviary_2": 6, "dev_aviary_4": 4}
MS = [10, 20, 40, 80, None]                                                          # None = all windows
REPS = 200
GRID = np.linspace(0.1, 1.2, 23)                                                     # cluster.METHODS["agglomerative"]
SEEDS = range(6)                                                                     # nodesc seeds; 1 = encoder.pt
FROZEN_THR = 0.6
LABEL = "explorativ (Tor 1 grenzwertig)"


def trained_path(s: int) -> Path:
    return OUT / "encoder.pt" if s == 1 else OUT / f"nodesc_seed{s}" / "encoder.pt"      # = stage2_seed{0,2}


def raw_mfcc(w: np.ndarray) -> np.ndarray:
    """reference_encoders.mfcc without its z-norm: that is applied per counted set (count_fn)."""
    import librosa
    m = librosa.feature.mfcc(y=w, sr=C.SR, n_mfcc=20, n_fft=C.N_FFT, hop_length=C.HOP)
    return np.concatenate([m.mean(2), m.std(2)], 1).astype(np.float32)


def collect_windows(aviaries: list[str], seed: int = 0) -> dict[str, np.ndarray]:
    """count.py's windows, bit for bit: same defaults, one rng over the aviaries in count.py's order."""
    import count
    a = argparse.Namespace(species=SP, k=None, min_conf=0.3, max_calls=512)
    rng, out = np.random.default_rng(seed), {}
    for av in aviaries:
        out[av], _ = count.collect(av, C.SPECIES[SP], a, rng)
    return out


def _render(job):
    import sets
    return sets.render(*job)


def val_windows() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import sets
    ss = sets.condition(SP, sets.cond_key("val"))
    n, tr = int(C.SPECIES[SP]["win_s"] * C.SR), sets.trim_s(SP)
    with ProcessPoolExecutor(12) as ex:
        w = list(ex.map(_render, [(s, n, tr) for s in ss], chunksize=2))
    return np.concatenate(w), np.cumsum([0] + [len(x) for x in w]), np.array([s["n_true"] for s in ss])


def encoders():
    """name -> embed(wav): trained seeds 0-5, random-init seeds 0-2 (architecture of encoder.pt), raw MFCC."""
    import torch
    from model import CallEncoder
    from train import DEV, embed, load_encoder
    out = {f"T{s}": (lambda e: lambda w: embed(e, w))(load_encoder(SP, trained_path(s))) for s in SEEDS}
    ck = torch.load(OUT / "encoder.pt", map_location="cpu")
    for s in range(3):
        torch.manual_seed(s)
        enc = CallEncoder(ck["bands"], ck["use_descriptors"], core=ck.get("core")).to(DEV).eval()
        out[f"R{s}"] = (lambda e: lambda w: embed(e, w))(enc)
    out["M"] = raw_mfcc
    return out


def do_embed(eval_aviaries: list[str] | None = None, path: Path = WT / "emb.npz"):
    """Dev (or, from eval_seeds.py after its freeze check, eval) windows + rebuilt val sets through every encoder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    wins = collect_windows(eval_aviaries or list(DEV_AV))
    z = {}
    if eval_aviaries is None:
        vw, off, n_true = val_windows()
        z.update(val_off=off, val_n_true=n_true)
    for name, f in encoders().items():
        for av, w in wins.items():
            z[f"{av}__{name}"] = f(w)
        if eval_aviaries is None:
            z[f"val__{name}"] = f(vw)
        print(name, {av: len(w) for av, w in wins.items()}, flush=True)
    np.savez(path, **z)
    return z


# ---- models on top of the embeddings ------------------------------------------------------------------
def l2(z):
    return z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)


def permuted(e: np.ndarray, seed: int, offset: int) -> np.ndarray:
    """Null (c): each window its own permutation of the dims -- norms kept, voice geometry destroyed.
    offset keeps the val windows' permutations apart from the real windows' (one stream per seed)."""
    rng = np.random.default_rng([108, 3, seed, offset])
    return np.stack([x[rng.permutation(len(x))] for x in e])


def models(z: dict, aviaries: list[str]) -> dict[str, dict]:
    """model -> {family, seed, val: [sets], <aviary>: windows, setnorm}; setnorm = z-norm per counted set (MFCC)."""
    off = z["val_off"]
    split = lambda e: [e[a:b] for a, b in zip(off[:-1], off[1:])]
    out = {}
    for s in range(6):
        out[f"T{s}"] = dict(family="trained", seed=s, val=split(z[f"val__T{s}"]), **{av: z[f"{av}__T{s}"] for av in aviaries})
    for s in range(3):
        out[f"R{s}"] = dict(family="null_a_random_init", seed=s, val=split(z[f"val__R{s}"]),
                            **{av: z[f"{av}__R{s}"] for av in aviaries})
        out[f"P{s}"] = dict(family="null_c_permuted", seed=s, val=split(permuted(z[f"val__T{s}"], s, 0)),
                            **{av: permuted(z[f"{av}__T{s}"], s, 1 + zlib.crc32(av.encode()) % 1000) for av in aviaries})
    out["M"] = dict(family="null_b_mfcc", seed=0, val=split(z["val__M"]), setnorm=True, **{av: z[f"{av}__M"] for av in aviaries})
    return out


def prep(e: np.ndarray, setnorm: bool) -> np.ndarray:
    return l2((e - e.mean(0)) / (e.std(0) + 1e-8)) if setnorm else e


def counts_at(e: np.ndarray, thrs) -> list[int]:
    """cluster.agglomerative at several thresholds, one linkage."""
    if len(e) < 2:
        return [len(e)] * len(thrs)
    L = linkage(pdist(e, "cosine"), "average")
    return [int(fcluster(L, t, "distance").max()) for t in thrs]


def _cal(job):
    e, setnorm = job
    return counts_at(prep(e, setnorm), GRID)


def calibrate(m: dict, n_true: np.ndarray) -> tuple[float, float]:
    """WP-402 rule: threshold with the smallest MAE on val__none0__none; ties -> smaller threshold."""
    with ProcessPoolExecutor(16) as ex:
        est = np.array(list(ex.map(_cal, [(e, m.get("setnorm", False)) for e in m["val"]], chunksize=8)))
    mae = np.abs(est - n_true[:, None]).mean(0)
    i = int(np.argmin(mae))
    return float(GRID[i]), float(mae[i])


def draws(av: str, n: int, m: int | None) -> list[np.ndarray]:
    if m is None or m >= n:
        return [np.arange(n)]
    rng = np.random.default_rng([108, zlib.crc32(av.encode()), m])
    return [rng.choice(n, m, replace=False) for _ in range(REPS)]


def _count(job):
    e, idx, setnorm, thr = job
    return [counts_at(prep(e[i], setnorm), [thr])[0] for i in idx]


def run_counts(ms: dict, thr: dict, truth: dict, m_list=MS) -> pd.DataFrame:
    rows = []
    with ProcessPoolExecutor(16) as ex:
        jobs = [(name, av, m) for name in ms for av in truth for m in m_list]
        res = ex.map(_count, [(ms[n][av], draws(av, len(ms[n][av]), m), ms[n].get("setnorm", False), thr[n])
                              for n, av, m in jobs], chunksize=1)
        for (name, av, m), est in zip(jobs, res):
            rows += [dict(model=name, family=ms[name]["family"], seed=ms[name]["seed"], threshold=thr[name], aviary=av,
                          truth=truth[av], m="alle" if m is None else str(m), n_windows=len(ms[name][av]), rep=i, estimate=v)
                     for i, v in enumerate(est)]
    return pd.DataFrame(rows)


def summarise(r: pd.DataFrame) -> pd.DataFrame:
    r = r.assign(ae=(r.estimate - r.truth).abs())
    g = r.groupby(["model", "family", "seed", "threshold", "aviary", "truth", "m", "n_windows"], sort=False)
    e = g.estimate
    s = pd.DataFrame(dict(reps=e.size(), median=e.median(), q05=e.quantile(0.05), q95=e.quantile(0.95), mean=e.mean(),
                          abs_err=g.ae.mean())).reset_index()
    avs = sorted(r.aviary.unique())
    if len(avs) == 2:                                                                 # K2: est(a) > est(b), paired by rep
        a, b = avs
        w = r.pivot_table(index=["model", "m", "rep"], columns="aviary", values="estimate").dropna()
        p = (w[a] > w[b]).groupby(level=[0, 1]).mean().rename(f"p_{a[-1]}_gt_{b[-1]}")
        s = s.merge(p.reset_index(), on=["model", "m"], how="left")
    return s.round(4)


def criteria(s: pd.DataFrame) -> dict:
    x = s.set_index(["model", "aviary", "m"])
    k1 = {av: float(x.loc[("T1", av, "alle"), "median"] - x.loc[("T1", av, "40"), "median"]) for av in DEV_AV}
    k2 = float(x.loc[("T1", "dev_aviary_2", "40"), "p_2_gt_4"])
    s40 = s[s.m == "40"]
    fam = s40.groupby(["family", "aviary"]).abs_err.mean().unstack()
    tr = s40[s40.model.isin(["T0", "T1", "T2"])].groupby("aviary").abs_err.mean()
    k3 = {f: {av: bool(tr[av] < fam.loc[f, av]) for av in DEV_AV} for f in fam.index if f != "trained"}
    res = dict(K1=dict(delta_median=k1, ok=all(abs(v) <= 1 for v in k1.values())),
               K2=dict(p_dev2_gt_dev4=k2, ok=k2 >= 0.80),
               K3=dict(trained_T0_2=tr.round(3).to_dict(), nulls=fam.drop(index="trained", errors="ignore").round(3).to_dict("index"),
                       per_null=k3, ok=all(all(v.values()) for v in k3.values())))
    res["verdict"] = "Stimmensignal belegt" if all(res[k]["ok"] for k in ("K1", "K2", "K3")) else "nicht belegt"
    res["failed"] = [k for k in ("K1", "K2", "K3") if not res[k]["ok"]]
    return res


def plot(s: pd.DataFrame, path: Path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = {"T1": ("trainiert Seed 1 (eingefroren)", "C0", "-"), "T0": ("trainiert Seed 0", "C0", ":"),
            "T2": ("trainiert Seed 2", "C0", "--"), "R0": ("Null a: Zufalls-Init", "C3", "-"),
            "M": ("Null b: MFCC", "C2", "-"), "P1": ("Null c: permutiert (Seed 1)", "C1", "-")}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for a, av in zip(ax, DEV_AV):
        d = s[s.aviary == av]
        for mdl, (lab, c, ls) in show.items():
            x = d[d.model == mdl]
            xs = [int(v) if v != "alle" else n for v, n in zip(x.m, x.n_windows)]
            a.plot(xs, x["median"], color=c, ls=ls, marker="o", ms=3, label=lab)
            if mdl in ("T1", "R0", "M", "P1"):
                a.fill_between(xs, x.q05, x.q95, color=c, alpha=0.12)
        a.axhline(DEV_AV[av], color="k", lw=0.8)
        a.set_xscale("log"); a.set_xlabel("Fenster m"); a.set_title(f"{av} (N = {DEV_AV[av]})", fontsize=9); a.grid(alpha=0.3)
    ax[0].set_ylabel("Schätzung (Median, 90-%-Band)"); ax[1].legend(fontsize=7)
    fig.suptitle(f"custom_1 Hadada · Schätzung vs. Fensterzahl · {LABEL}", fontsize=10)
    fig.tight_layout(); fig.savefig(path.with_suffix(".pdf")); fig.savefig(path.with_suffix(".png"), dpi=120)


def thresholds(ms: dict, n_true: np.ndarray) -> pd.DataFrame:
    """Own calibration for every model; trained seeds 0-2 must reproduce their cluster.json (checked)."""
    rows = []
    for name, m in ms.items():
        t, mae = calibrate(m, n_true)
        rows.append(dict(model=name, family=m["family"], seed=m["seed"], threshold=t, synthetic_val_mae=round(mae, 3)))
        print(f"{name}: threshold {t:.2f}  val MAE {mae:.3f}", flush=True)
    return pd.DataFrame(rows)


def run():
    z = dict(np.load(WT / "emb.npz"))
    ms = models(z, list(DEV_AV))
    th = thresholds(ms, z["val_n_true"])
    known = {0: 0.4, 1: FROZEN_THR, 2: 0.6}                                            # cluster.json of the seeds
    for s, t in known.items():
        got = th.set_index("model").threshold[f"T{s}"]
        if abs(got - t) > 1e-9:
            print(f"WARN T{s}: recalibrated {got} != cluster.json {t}; cluster.json is used (pre-registered)")
    th.loc[th.model.isin([f"T{s}" for s in known]), "threshold"] = th.model.map({f"T{s}": t for s, t in known.items()})
    th.to_csv(WT / "thresholds.csv", index=False)
    thr = th.set_index("model").threshold.to_dict()
    r = run_counts(ms, thr, DEV_AV)
    fixed = {f"T{s}_thr0.6": dict(ms[f"T{s}"], family="trained_fixed0.6") for s in (0, 2)}   # reported only
    r = pd.concat([r, run_counts(fixed, {k: FROZEN_THR for k in fixed}, DEV_AV)], ignore_index=True)
    r.to_csv(WT / "reps.csv.gz", index=False)
    s = summarise(r).assign(label=LABEL)
    s.to_csv(OUT / "window_test.csv", index=False)
    crit = criteria(s[s.family != "trained_fixed0.6"])
    s40 = s[s.m.isin(["40", "alle"])].set_index(["model", "aviary", "m"])
    crit["reported_only"] = {
        f"T{k}": dict(K1={av: float(s40.loc[(f"T{k}", av, "alle"), "median"] - s40.loc[(f"T{k}", av, "40"), "median"])
                          for av in DEV_AV}, K2=float(s40.loc[(f"T{k}", "dev_aviary_2", "40"), "p_2_gt_4"])) for k in range(6)}
    crit["slope_per_window_40_to_all"] = {
        m: {av: round(float((s40.loc[(m, av, "alle"), "median"] - s40.loc[(m, av, "40"), "median"])
                            / (s40.loc[(m, av, "alle"), "n_windows"] - 40)), 4) for av in DEV_AV}
        for m in ["T0", "T1", "T2", "R0", "R1", "R2", "M", "P0", "P1", "P2"]}
    json.dump(crit, open(OUT / "window_test_criteria.json", "w"), indent=2)
    plot(s, OUT / "window_test")
    with pd.option_context("display.width", 220, "display.max_rows", 400):
        print(s.drop(columns=["label"]))
    print(json.dumps(crit, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["embed", "run"])
    a = ap.parse_args()
    if a.what == "embed":
        z = do_embed()
        old = {av: np.load(OUT / f"real_emb_{av}.npz")["emb"] for av in DEV_AV}              # count.py's windows?
        dev = {av: float(np.abs(z[f"{av}__T1"] - old[av]).max()) for av in DEV_AV}
        sv = np.load(OUT / "sets_emb" / "val__none0__none.npz")["emb"].astype(np.float32)
        dv = float(np.abs(z["val__T1"] - sv).max()) if len(sv) == len(z["val__T1"]) else float("nan")
        print("check vs count.py embeddings", dev, "| vs sets_emb", dv, flush=True)
        if max(dev.values()) > 1e-3 or not dv < 5e-3:
            raise SystemExit("window check failed")
    else:
        run()


if __name__ == "__main__":
    sys.exit(main())

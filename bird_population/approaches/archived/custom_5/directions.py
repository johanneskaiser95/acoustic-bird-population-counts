#!/usr/bin/env python3
"""Direction per call event (WP-C5-03): distinguishable source directions per clip from the stereo pair.

Why: the spaced pair (0.17 m, WP-C5-02) gives every call a TDOA; calls from different places in one
2.75 s clip are different birds, so the number of distinguishable directions per clip bounds the
callers from below. It counts places, not birds (front/back and cone ambiguity, a sitting flock is
one place), so only its tail is meant as a bound.

Events come from the custom_1 segmenter (count.events with count.SEG per species) on the mono mix at
32 kHz, as custom_1 sees them; TDOA (GCC-PHAT) and ILD are measured on the 48 kHz stereo samples of
the same span, in the same band. Events longer than WIN are cut into equal windows <= WIN, because
one TDOA per chorus event would average several sources.

Resolution: two windows are one direction unless TDOA or ILD differ by more than delta = Q x the SD of
a difference between two windows of one source. That SD comes from the two halves of each window (same
source, same place; MAD, so real source changes inside a window count little): SD(half1 - half2) /
sqrt(2). Per species, pooled over its dev rows (target and background windows; < 100 pairs -> all
species pooled), floored at 1 sample (WP-C5-02), frozen for eval.
Clustering: complete linkage, Chebyshev distance in (TDOA/delta_t, ILD/delta_i), cut at 1.

    ./directions.py windows [--eval]     per window TDOA/ILD, target + background clips -> results/windows_<row>.parquet
    ./directions.py count [--eval]       results/resolution.csv (dev only), results/directions_<aviary>.csv,
                                         results/directions.csv

Background = random clips without any detection of the target or its aliases: the same pipeline on
clips where the target is not heard, i.e. what the room and the other residents alone produce.
"""
from __future__ import annotations
import argparse, importlib.util, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.signal import resample_poly

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RES = HERE / "results"
sys.path.insert(0, str(ROOT / "approaches/archived/custom_1"))
import count  # noqa: E402  (custom_1 segmenter, read-only)
from channels import SR, N, _peak  # noqa: E402

DEV_ROWS = [("flamingo", "dev_aviary_4"), ("flamingo", "dev_aviary_6"), ("quelea", "dev_aviary_3"), ("hadada", "dev_aviary_4")]
EVAL_ROWS = [("flamingo", "eval_aviary_4"), ("flamingo", "eval_aviary_8"), ("quelea", "eval_aviary_2"),
             ("hadada", "eval_aviary_6"), ("hadada", "eval_aviary_7")]               # after the freeze only (WP-C5-06)
EXCLUDE_DAYS = {"eval_aviary_6": {"d8"}}                                            # right channel dead (WP-C5-01)
MIN_CONF, N_BG, WORKERS = 0.3, 3000, 12
WIN = int(0.25 * SR)                  # window length cap (samples, 48 kHz)
MIN_EV = 0.08                         # s, as count.isolated
LAGZ, PHYS = 600, 28                  # z over +-12.5 ms (as WP-C5-02 frames); peak within +-0.58 ms (d/c + 3 samples)
Z_WIN, Q = 8.0, 2.58                  # salient window; delta = Q x SD of a same-source difference
MIN_PAIRS = 100
COLS = ["event", "t0", "dur", "tdoa", "peak", "z", "ild", "tdoa1", "z1", "ild1", "tdoa2", "z2", "ild2"]


def gcc_phat(x: np.ndarray, y: np.ndarray, band) -> tuple[float, float, float, float]:
    """-> (tdoa samples, peak, z, ild dB) in band; lag > 0 = left lags (channels.py convention)."""
    n = len(x)
    w = np.hanning(n)
    nf = 1 << int(np.ceil(np.log2(2 * n)))
    X, Y = np.fft.rfft(x * w, nf), np.fft.rfft(y * w, nf)
    f = np.fft.rfftfreq(nf, 1 / SR)
    m = (f >= band[0]) & (f <= band[1])
    pX, pY = np.sum(np.abs(X[m]) ** 2), np.sum(np.abs(Y[m]) ** 2)
    if pX <= 0 or pY <= 0:
        return np.nan, np.nan, np.nan, np.nan
    G = X * np.conj(Y)
    G = G / np.maximum(np.abs(G), 1e-20)
    G[~m] = 0
    c = np.fft.irfft(G, nf) / (m.sum() * 2 / nf)
    c = np.concatenate([c[-LAGZ:], c[:LAGZ + 1]])
    lags = np.arange(-LAGZ, LAGZ + 1)
    ph = np.abs(lags) <= PHYS
    lag, v = _peak(c[ph], lags[ph])
    mad = np.median(np.abs(c - np.median(c))) * 1.4826
    return lag, v, (v - np.median(c)) / max(mad, 1e-12), 10 * np.log10(pX / pY)


def windows(job) -> tuple[int, np.ndarray] | None:
    """One clip -> (n_events, array rows COLS); None if unreadable or not stereo."""
    path, band, k, gap = job
    try:
        a, sr = sf.read(path, frames=N, dtype="float64", always_2d=True)
    except Exception:
        return None
    if sr != SR or a.shape[1] != 2 or len(a) < N:
        return None
    L, R = a[:, 0] - a[:, 0].mean(), a[:, 1] - a[:, 1].mean()
    x32 = resample_poly(a.mean(1), count.C.SR, SR).astype(np.float32)
    ev = [(s, t) for s, t in count.events(x32, band, k, gap) if t - s >= MIN_EV * count.C.SR]
    out = []
    for i, (s, t) in enumerate(ev):
        s48, t48 = int(s * SR / count.C.SR), min(N, int(t * SR / count.C.SR))
        nw = int(np.ceil((t48 - s48) / WIN))
        for u, v in zip(*(lambda e: (e[:-1], e[1:]))(np.linspace(s48, t48, nw + 1).astype(int))):
            h = (u + v) // 2
            out.append([i, u / SR, (v - u) / SR, *gcc_phat(L[u:v], R[u:v], band),
                        *(lambda r: (r[0], r[2], r[3]))(gcc_phat(L[u:h], R[u:h], band)),
                        *(lambda r: (r[0], r[2], r[3]))(gcc_phat(L[h:v], R[h:v], band))])
    return len(ev), np.asarray(out, np.float32).reshape(-1, len(COLS))


def day_of(f: str) -> str:
    return re.match(r"rec_(d\d+)_", f).group(1)


def clip_sets(sp: str, aviary: str) -> pd.DataFrame:
    """target clips (target/alias >= MIN_CONF) and N_BG background clips (no target/alias at any confidence)."""
    spec = count.C.SPECIES[sp]
    paths = {p.name: p for p in (count.C.CORPUS / aviary).glob("chunk_*/*.wav")}
    tgt = count.target_files(aviary, spec, MIN_CONF)
    heard = set(count.target_files(aviary, spec, 0.0).File)
    bg = sorted(set(paths) - heard)
    bg = [bg[i] for i in sorted(np.random.default_rng(0).choice(len(bg), min(N_BG, len(bg)), replace=False))]
    d = pd.concat([pd.DataFrame(dict(file=tgt.File, conf=tgt.Confidence, set="target")),
                   pd.DataFrame(dict(file=bg, conf=0.0, set="background"))], ignore_index=True)
    d = d[d.file.isin(paths)].copy()
    d["day"] = d.file.map(day_of)
    d = d[~d.day.isin(EXCLUDE_DAYS.get(aviary, ()))]
    d["path"] = d.file.map(paths)
    return d.reset_index(drop=True)


def rows_for(eval_: bool):
    if not eval_:
        return DEV_ROWS
    spec = importlib.util.spec_from_file_location("freeze", ROOT / "approaches/archived/custom_1/freeze.py")
    fz = importlib.util.module_from_spec(spec); spec.loader.exec_module(fz)
    fz.check("approaches/archived/custom_5", "main")                                           # raises before any eval read
    return EVAL_ROWS


def run_windows(eval_: bool):
    for sp, av in rows_for(eval_):
        band, k, gap, _ = count.seg_args(sp)
        d = clip_sets(sp, av)
        with ProcessPoolExecutor(WORKERS) as ex:
            res = list(ex.map(windows, [(p, band, k, gap) for p in d.path], chunksize=32))
        d["readable"] = [r is not None for r in res]
        d["n_events"] = [r[0] if r else -1 for r in res]
        parts = [pd.DataFrame(r[1], columns=COLS).assign(clip=i) for i, r in enumerate(res) if r is not None and len(r[1])]
        w = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLS + ["clip"])
        d.drop(columns="path").to_parquet(RES / f"clips_{sp}_{av}.parquet")
        w.to_parquet(RES / f"windows_{sp}_{av}.parquet")
        print(f"{sp} {av}: {len(d)} clips ({(d.set == 'target').sum()} target), {(~d.readable).sum()} unreadable, "
              f"{len(w)} windows, salient {(w.z >= Z_WIN).mean():.2f}", flush=True)


def resolution() -> pd.DataFrame:
    """delta per species from all its dev windows (target + background: a property of band and room, not of
    the target) whose halves are both salient; < MIN_PAIRS pairs -> pooled over all species."""
    sd = lambda x: 1.4826 * float(np.median(np.abs(x - np.median(x)))) / np.sqrt(2)
    pairs = {}
    for s, a in DEV_ROWS:
        w = pd.read_parquet(RES / f"windows_{s}_{a}.parquet")
        pairs.setdefault(s, []).append(w[(w.z1 >= Z_WIN) & (w.z2 >= Z_WIN)])
    pairs = {s: pd.concat(v) for s, v in pairs.items()}
    pool = pd.concat(pairs.values())
    rows = []
    for sp, w in pairs.items():
        src = w if len(w) >= MIN_PAIRS else pool
        st, si = sd(src.tdoa1 - src.tdoa2), sd(src.ild1 - src.ild2)
        rows.append(dict(species=sp, n_pairs=len(w), source=sp if src is w else "pooled", sd_tdoa_samples=st, sd_ild_db=si,
                         delta_tdoa_samples=max(1.0, Q * st), delta_ild_db=Q * si,
                         frac_pairs_beyond_delta=float(np.mean((np.abs(src.tdoa1 - src.tdoa2) > max(1.0, Q * st))
                                                               | (np.abs(src.ild1 - src.ild2) > Q * si)))))
    r = pd.DataFrame(rows)
    r.to_csv(RES / "resolution.csv", index=False, float_format="%.4g")
    return r


def n_dirs(w: pd.DataFrame, dt: float, di: float) -> int:
    if len(w) <= 1:
        return len(w)
    Z = linkage(np.c_[w.tdoa / dt, w.ild / di], method="complete", metric="chebyshev")
    return int(fcluster(Z, 1.0, criterion="distance").max())


def q(x, p):
    return float(np.percentile(x, p)) if len(x) else np.nan


def run_count(eval_: bool):
    rows_ = rows_for(eval_)
    res = resolution() if not eval_ else pd.read_csv(RES / "resolution.csv")      # eval uses the dev delta
    res = res.set_index("species")
    summ = []
    for av in dict.fromkeys(a for _, a in rows_):
        per = []
        for sp in [s for s, a in rows_ if a == av]:
            dt, di = res.loc[sp, "delta_tdoa_samples"], res.loc[sp, "delta_ild_db"]
            d = pd.read_parquet(RES / f"clips_{sp}_{av}.parquet")
            w = pd.read_parquet(RES / f"windows_{sp}_{av}.parquet")
            ws = w[w.z >= Z_WIN]
            g = dict(tuple(ws.groupby("clip")))
            d["n_windows"] = d.index.map(w.groupby("clip").size()).fillna(0).astype(int)
            d["n_salient"] = d.index.map(ws.groupby("clip").size()).fillna(0).astype(int)
            d["n_dirs"] = [n_dirs(g[i], dt, di) if i in g else 0 for i in d.index]
            d["tdoa_range"] = d.index.map(ws.groupby("clip").tdoa.agg(lambda x: x.max() - x.min())).fillna(0)
            d = d[d.readable].assign(species=sp, aviary=av)
            per.append(d)
            for (st, day), h in [((s, "all"), h) for s, h in d.groupby("set")] + list(d.groupby(["set", "day"])):
                x = h.n_dirs.to_numpy()
                summ.append(dict(species=sp, aviary=av, set=st, day=day, n_clips=len(h), frac_salient=float(np.mean(h.n_salient > 0)),
                                 events_mean=h.n_events.mean(), salient_mean=h.n_salient.mean(), dirs_mean=x.mean(),
                                 dirs_p50=q(x, 50), dirs_p90=q(x, 90), dirs_p99=q(x, 99), dirs_max=int(x.max()),
                                 tdoa_range_p90=q(h.tdoa_range, 90)))
        cols = ["species", "set", "file", "day", "conf", "n_events", "n_windows", "n_salient", "n_dirs", "tdoa_range"]
        pd.concat(per)[cols].to_csv(RES / f"directions_{av}.csv", index=False, float_format="%.4g")
    s = pd.DataFrame(summ).sort_values(["species", "aviary", "set", "day"], ascending=[True, True, False, True])
    out = RES / ("directions_eval.csv" if eval_ else "directions.csv")
    s.to_csv(out, index=False, float_format="%.4g")
    pd.set_option("display.width", 250)
    print(res.to_string(float_format=lambda v: f"{v:.3g}"))
    print(s.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["windows", "count"])
    ap.add_argument("--eval", action="store_true", help="eval rows; needs the freeze record (WP-C5-06)")
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    (run_windows if a.step == "windows" else run_count)(a.eval)

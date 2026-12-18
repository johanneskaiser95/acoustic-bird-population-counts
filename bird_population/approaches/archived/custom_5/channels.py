#!/usr/bin/env python3
"""Channel inventory (WP-C5-01) and microphone geometry (WP-C5-02) of all 16 aviaries.

Whether the second channel carries spatial information is a property of the recorder,
not of the birds, so eval audio is read here (explicitly allowed by WP-C5-01); nothing
target-related is computed.

    ./channels.py scan        per-clip stats of 500 clips/aviary (stratified by day) -> results/
    ./channels.py classify    per aviary-day class -> results/channels.csv
    ./channels.py geometry    GCC-PHAT TDOA histograms -> results/geometry.csv + png

Sign convention: lag > 0 = the left channel lags, i.e. the sound reached the right mic first.
"""
from __future__ import annotations
import re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CORPUS = ROOT / "data/biodcase2026"
RES = HERE / "results"
SR, N = 48_000, 132_000                   # read the first 2.75 s everywhere (dev_2 is 5.25 s)
BAND = (300, 10_000)
MAXLAG = int(0.025 * SR)                  # +-25 ms = +-8.6 m path difference
FRAME, FHOP = 4096, 2048                  # frame-level GCC-PHAT for denser TDOA histograms
N_PER_AVIARY, MIN_PER_DAY = 500, 50
XC_MIN, LAG0, ILD_SMALL = 0.1, 2, 6.0     # salient xcorr peak; "lag ~ 0" = +-2 samples (42 us); ILD in dB
Z_MIN, Z_FRAME = 10.0, 8.0                # GCC-PHAT peak salience (robust z over lags): clip, frame
C = 343.0
AVIARIES = [f"dev_aviary_{i}" for i in range(1, 7)] + [f"eval_aviary_{i}" for i in range(1, 11)]
TARGET_ROWS = [("flamingo", a) for a in ("dev_aviary_2", "dev_aviary_4", "dev_aviary_5", "dev_aviary_6",
                                          "eval_aviary_4", "eval_aviary_8")] + \
              [("quelea", a) for a in ("dev_aviary_1", "dev_aviary_3", "eval_aviary_1", "eval_aviary_2")] + \
              [("hadada", a) for a in ("dev_aviary_2", "dev_aviary_4", "eval_aviary_6", "eval_aviary_7")]


def day_of(p: Path) -> str:
    return re.match(r"rec_(d\d+)_", p.name).group(1)


def sample(aviary: str, seed: int = 0) -> list[Path]:
    files = sorted((CORPUS / aviary).glob("chunk_*/*.wav"))
    by_day: dict[str, list[Path]] = {}
    for f in files:
        by_day.setdefault(day_of(f), []).append(f)
    k = max(MIN_PER_DAY, -(-N_PER_AVIARY // len(by_day)))
    rng = np.random.default_rng(seed)
    out = []
    for d in sorted(by_day):
        fs = by_day[d]
        out += [fs[i] for i in sorted(rng.choice(len(fs), min(k, len(fs)), replace=False))]
    return out


def _band(X: np.ndarray, n: int) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1 / SR)
    return (f >= BAND[0]) & (f <= BAND[1])


def _peak(c: np.ndarray, lags: np.ndarray) -> tuple[float, float]:
    """Parabolic sub-sample peak of a correlation over `lags` (samples)."""
    i = int(np.argmax(c))
    d = 0.0
    if 0 < i < len(c) - 1:
        a, b, e = c[i - 1], c[i], c[i + 1]
        den = a - 2 * b + e
        d = 0.5 * (a - e) / den if den != 0 else 0.0
    return float(lags[i] + d), float(c[i])


def gcc(x: np.ndarray, y: np.ndarray, maxlag: int, phat: bool) -> tuple[np.ndarray, np.ndarray]:
    n = len(x)
    nf = 1 << int(np.ceil(np.log2(2 * n)))
    X, Y = np.fft.rfft(x, nf), np.fft.rfft(y, nf)
    m = _band(X, nf)
    G = X * np.conj(Y)
    if phat:
        G = G / np.maximum(np.abs(G), 1e-20)
        G[~m] = 0
        norm = m.sum() * 2 / nf                   # identical signals -> 1.0 at lag 0
    else:
        G[~m] = 0
        norm = np.sqrt(np.sum(np.abs(X[m]) ** 2) * np.sum(np.abs(Y[m]) ** 2)) * 2 / nf
    c = np.fft.irfft(G, nf) / max(norm, 1e-30)
    c = np.concatenate([c[-maxlag:], c[:maxlag + 1]])
    return c, np.arange(-maxlag, maxlag + 1)


def clip_stats(path: Path) -> tuple[dict, np.ndarray] | None:
    try:
        a, sr = sf.read(path, frames=N, dtype="float64", always_2d=True)
    except Exception:
        return None
    if sr != SR or a.shape[1] != 2 or len(a) < N:
        return None
    L, R = a[:, 0] - a[:, 0].mean(), a[:, 1] - a[:, 1].mean()
    pL, pR = np.mean(L ** 2), np.mean(R ** 2)
    FL, FR = np.fft.rfft(L), np.fft.rfft(R)
    m = _band(FL, N)
    bL, bR = np.fft.irfft(FL * m, N), np.fft.irfft(FR * m, N)
    pbL, pbR = np.mean(bL ** 2), np.mean(bR ** 2)
    db = lambda p: 10 * np.log10(max(p, 1e-20))
    cc, lags = gcc(L, R, MAXLAG, phat=False)
    xl, xv = _peak(cc, lags)
    ph, _ = gcc(L, R, MAXLAG, phat=True)
    tl, tv = _peak(ph, lags)
    mad = np.median(np.abs(ph - np.median(ph))) * 1.4826
    row = dict(file=path.name, day=day_of(path), identical=bool(np.array_equal(a[:, 0], a[:, 1])),
               lvl_L=db(pL), lvl_R=db(pR), ild=db(pL) - db(pR), ild_band=db(pbL) - db(pbR),
               corr=float(np.corrcoef(L, R)[0, 1]) if pL > 0 and pR > 0 else np.nan,
               corr_band=float(np.corrcoef(bL, bR)[0, 1]) if pbL > 0 and pbR > 0 else np.nan,
               xc_peak=xv, xc_lag=xl, phat_peak=tv, phat_lag=tl,
               phat_z=float((tv - np.median(ph)) / max(mad, 1e-12)))
    fr = []                                                  # frame-level TDOA (lag, peak, z)
    for s in range(0, N - FRAME + 1, FHOP):
        x, y = L[s:s + FRAME], R[s:s + FRAME]
        if np.mean(x ** 2) == 0 or np.mean(y ** 2) == 0:
            continue
        c, lg = gcc(x * np.hanning(FRAME), y * np.hanning(FRAME), MAXLAG // 2, phat=True)
        l, v = _peak(c, lg)
        md = np.median(np.abs(c - np.median(c))) * 1.4826
        fr.append((l, v, (v - np.median(c)) / max(md, 1e-12)))
    return row, np.asarray(fr, np.float32).reshape(-1, 3)




def scan():
    RES.mkdir(parents=True, exist_ok=True)
    jobs = [(a, f) for a in AVIARIES for f in sample(a)]
    print(f"{len(jobs)} clips", flush=True)
    with ProcessPoolExecutor(16) as pool:
        out = list(pool.map(clip_stats, [f for _, f in jobs], chunksize=16))
    rows, frames = [], {a: [] for a in AVIARIES}
    for (a, f), r in zip(jobs, out):
        if r is None:
            print(f"unreadable: {f}", flush=True)
            continue
        rows.append(dict(aviary=a, **r[0]))
        frames[a].append(np.c_[r[1], np.full(len(r[1]), int(r[0]["day"][1:]))].astype(np.float32))  # lag, peak, z, day
    pd.DataFrame(rows).to_csv(RES / "channels_clips.csv", index=False, float_format="%.5g")
    np.savez_compressed(RES / "tdoa_frames.npz", **{a: np.concatenate(v) for a, v in frames.items()})


def summarise(g: pd.DataFrame) -> dict:
    sal = g[g.xc_peak >= XC_MIN]
    ms = lambda s: 1000 * s / SR
    return dict(n=len(g), frac_identical=g.identical.mean(),
                lvl_L_med=g.lvl_L.median(), lvl_R_med=g.lvl_R.median(),
                ild_med=g.ild.median(), ild_p10=g.ild.quantile(.1), ild_p90=g.ild.quantile(.9),
                ild_band_med=g.ild_band.median(), corr_med=g["corr"].median(), corr_band_med=g.corr_band.median(),
                xc_peak_med=g.xc_peak.median(), frac_xc_salient=len(sal) / max(len(g), 1),
                frac_lag0=(sal.xc_lag.abs() <= LAG0).mean() if len(sal) else np.nan,
                abslag_med_ms=ms(sal.xc_lag.abs().median()) if len(sal) else np.nan,
                lag_p05_ms=ms(sal.xc_lag.quantile(.05)) if len(sal) else np.nan,
                lag_p95_ms=ms(sal.xc_lag.quantile(.95)) if len(sal) else np.nan)


def classify_row(r) -> str:
    if r.frac_identical >= 0.9:
        return "dual-mono"
    if abs(r.ild_med) > 30:
        return "defekt"
    if r.frac_lag0 >= 0.8 and abs(r.ild_med) <= ILD_SMALL:
        return "koinzident"
    return "abstandspaar"


def classify():
    df = pd.read_csv(RES / "channels_clips.csv")
    rows = []
    for a, g in df.groupby("aviary", sort=False):
        rows.append(dict(aviary=a, day="all", **summarise(g)))
        rows += [dict(aviary=a, day=d, **summarise(h)) for d, h in g.groupby("day")]
    out = pd.DataFrame(rows)
    out["cls"] = out.apply(classify_row, axis=1)
    days = out[out.day != "all"]
    for a, g in days.groupby("aviary", sort=False):             # the "all" row names days that deviate
        main = g.cls.mode()[0]
        odd = g[g.cls != main]
        out.loc[(out.aviary == a) & (out.day == "all"), ["cls", "odd_days"]] = \
            [main, ";".join(f"{d}:{c}" for d, c in zip(odd.day, odd.cls))]
    out.to_csv(RES / "channels.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 250)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    app = []
    for sp, a in TARGET_ROWS:
        r = out[(out.aviary == a) & (out.day == "all")].iloc[0]
        ok = r.cls in ("abstandspaar", "koinzident")
        app.append(dict(species=sp, aviary=a, cls=r.cls, applicable=ok,
                        exclude_days=";".join(d.split(":")[0] for d in str(r.odd_days).split(";") if d and d != "nan") if ok else ""))
    app = pd.DataFrame(app)
    app.to_csv(RES / "applicable.csv", index=False)
    print(app.to_string(index=False))


def geometry():
    """Spaced pair: TDOA = d/c * cos(theta); for sources spread in azimuth the |TDOA| histogram
    piles up at d/c (arcsine law, its p95 is already 0.997 d/c), so its upper edge gives the
    spacing. Defective days are dropped; dual-mono and dead-channel pairs carry level only."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ch = pd.read_csv(RES / "channels.csv")
    cls = ch[ch.day == "all"].set_index("aviary").cls
    bad = {(a, int(d[1:])) for a, d, c in zip(ch.aviary, ch.day, ch.cls) if d != "all" and c == "defekt"}
    clips = pd.read_csv(RES / "channels_clips.csv")
    clips = clips[[(a, int(d[1:])) not in bad for a, d in zip(clips.aviary, clips.day)]]
    fr = np.load(RES / "tdoa_frames.npz")
    ms = 1000 / SR
    rows = []
    fig, axs = plt.subplots(4, 4, figsize=(16, 11), sharex=True)
    bins = (np.arange(-48, 50) - 0.5) * ms                     # 1-sample bins, +-1 ms
    for ax, a in zip(axs.flat, AVIARIES):
        f = fr[a]
        f = f[[(a, int(d)) not in bad for d in f[:, 3]]]
        fs = f[f[:, 2] >= Z_FRAME, 0] * ms
        cl = clips[(clips.aviary == a) & (clips.phat_z >= Z_MIN)].phat_lag.to_numpy() * ms
        spaced = cls[a] == "abstandspaar" and len(cl) >= 100
        q = lambda x, p: float(np.percentile(np.abs(x), p)) if len(x) else np.nan
        r = dict(aviary=a, cls=cls[a], excluded_days=";".join(f"d{d}" for b, d in sorted(bad) if b == a),
                 n_clips_salient=len(cl), clip_abs_tdoa_p50_ms=q(cl, 50), clip_abs_tdoa_p95_ms=q(cl, 95),
                 clip_abs_tdoa_p99_ms=q(cl, 99), clip_frac_lag0=np.mean(np.abs(cl) <= LAG0 * ms) if len(cl) else np.nan,
                 n_frames_salient=len(fs), frame_abs_tdoa_p99_ms=q(fs, 99), frac_outside_1ms=np.mean(np.abs(cl) > 1) if len(cl) else np.nan)
        r["geometry"] = "abstand" if spaced else {"koinzident": "nur Pegel", "defekt": "keine (Kanal tot)",
                                                  "dual-mono": "keine (mono)"}.get(cls[a], "unklar")
        r["spacing_m"] = r["clip_abs_tdoa_p99_ms"] / 1000 * C if spaced else np.nan
        r["spacing_frame_m"] = r["frame_abs_tdoa_p99_ms"] / 1000 * C if spaced else np.nan
        lo, hi = (np.percentile(cl, [1, 99]) if len(cl) else (np.nan, np.nan))
        r["two_sided"] = bool(spaced and min(-lo, hi) >= 0.7 * max(-lo, hi))  # both endfire edges seen
        r["reliable"] = bool(r["two_sided"] and abs(r["clip_abs_tdoa_p99_ms"] - r["frame_abs_tdoa_p99_ms"]) <= 0.05)
        rows.append(r)
        if len(fs):
            ax.hist(fs, bins=bins, density=True, color="0.75", label=f"frames z>={Z_FRAME:g} (n={len(fs)})")
        if len(cl):
            ax.hist(cl, bins=bins, density=True, histtype="step", color="0.1", label=f"clips z>={Z_MIN:g} (n={len(cl)})")
        if spaced:
            for s in (-1, 1):
                ax.axvline(s * r["clip_abs_tdoa_p99_ms"], color="C3", lw=0.8)
        ax.set_title(f"{a} [{cls[a]}]" + (f"  d~{r['spacing_m']:.2f} m" if spaced else ""), fontsize=9)
        if len(fs) or len(cl):
            ax.legend(fontsize=6, loc="upper left")
    for ax in axs[-1]:
        ax.set_xlabel("TDOA (ms), >0: right mic first")
    fig.suptitle(f"GCC-PHAT TDOA {BAND[0]}-{BAND[1]} Hz, 500 clips/aviary; red = clip p99 |TDOA|; defective days dropped")
    fig.tight_layout()
    fig.savefig(RES / "tdoa_hist.png", dpi=110)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "geometry.csv", index=False, float_format="%.4g")
    rel = out[out.reliable]
    print(f"reliable: {len(rel)} aviaries, spacing median {rel.spacing_m.median():.3f} m "
          f"(range {rel.spacing_m.min():.3f}-{rel.spacing_m.max():.3f})")
    pd.set_option("display.width", 250)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    {"scan": scan, "classify": classify, "geometry": geometry}[sys.argv[1]]()

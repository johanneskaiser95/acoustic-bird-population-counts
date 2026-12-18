#!/usr/bin/env python3
"""Interaural coherence as a chorus feature (WP-C5-04).

Why: one source gives two copies of one signal (MSC near 1 up to the room's reverberation); many
simultaneous sources at different delays average out in the cross-spectrum, so the magnitude-squared
coherence in the target band should fall with the number of callers. No mono feature sees this.
The room itself also lowers coherence (a diffuse field of a 0.17 m pair is sinc^2(2 f d / c), 0.11 averaged
over the flamingo band, 0.03 hadada, 0.002 quelea), so the same statistic on clips without the target is
subtracted: delta = target statistic - background median, per aviary and per day.

    ./coherence.py clips      MSC (scipy.signal.coherence, nperseg 1024) per clip and band, all clips of the
                              stereo dev aviaries -> results/coherence_clips.parquet
    ./coherence.py summary    -> results/coherence.csv (target rows, aviary + day), results/coherence_rho.csv,
                              results/coherence_pairs.csv (all dev species x stereo aviary, wide band, supplementary)
    --eval                    either step on the stereo eval target rows, only after the freeze (WP-C5-06);
                              -> coherence_clips_eval.parquet, coherence_eval.csv (no counts, no rho)
"""
from __future__ import annotations
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
from scipy.signal import coherence, welch
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RES = HERE / "results"
sys.path.insert(0, str(ROOT / "approaches/archived/custom_1"))
import count  # noqa: E402
from channels import SR, N  # noqa: E402
from directions import EXCLUDE_DAYS, rows_for  # noqa: E402

AVIARIES = ["dev_aviary_3", "dev_aviary_4", "dev_aviary_6"]                          # stereo dev (WP-C5-01)
ROWS = [("flamingo", "dev_aviary_4"), ("flamingo", "dev_aviary_6"), ("quelea", "dev_aviary_3"), ("hadada", "dev_aviary_4")]
BANDS = {sp: count.seg_args(sp)[0] for sp in ("flamingo", "quelea", "hadada")} | {"wide": (300, 10_000)}
TRUTH = {"flamingo": {"dev_aviary_4": 161, "dev_aviary_6": 52}, "quelea": {"dev_aviary_3": 61}, "hadada": {"dev_aviary_4": 4}}
MIN_CONF, NPERSEG, D_M, C = 0.3, 1024, 0.173, 343.0                                  # D_M: median spacing (WP-C5-02)
MIN_CLIPS = 50


def clip(path: Path) -> dict | None:
    try:
        a, sr = sf.read(path, frames=N, dtype="float64", always_2d=True)
    except Exception:
        return None
    if sr != SR or a.shape[1] != 2 or len(a) < N:
        return None
    L, R = a[:, 0], a[:, 1]
    f, msc = coherence(L, R, fs=SR, nperseg=NPERSEG)
    _, p = welch(a.mean(1), fs=SR, nperseg=NPERSEG)
    out = dict(file=path.name)
    for b, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f <= hi)
        out[f"coh_{b}"] = float(np.mean(msc[m]))
        out[f"lvl_{b}"] = float(10 * np.log10(np.sum(p[m]) * (f[1] - f[0]) + 1e-20))
    return out


def diffuse(lo: float, hi: float) -> float:
    f = np.linspace(lo, hi, 2000)
    return float(np.mean(np.sinc(2 * f * D_M / C) ** 2))


def run_clips(eval_: bool):
    rows = []
    for av in (AVIARIES if not eval_ else list(dict.fromkeys(a for _, a in rows_for(True)))):
        paths = sorted((count.C.CORPUS / av).glob("chunk_*/*.wav"))
        with ProcessPoolExecutor(12) as ex:
            res = list(ex.map(clip, paths, chunksize=64))
        rows += [dict(aviary=av, **r) for r in res if r is not None]
        print(av, len(paths), "clips,", sum(r is None for r in res), "unreadable", flush=True)
    d = pd.DataFrame(rows)
    d["day"] = d.file.str.extract(r"rec_(d\d+)_")[0]
    d.to_parquet(RES / f"coherence_clips{'_eval' if eval_ else ''}.parquet")


def stats(t: pd.Series, bg: pd.Series) -> dict:
    return dict(n_target=len(t), n_bg=len(bg), coh_med=t.median(), coh_p10=t.quantile(.1), bg_med=bg.median(),
                bg_p10=bg.quantile(.1), delta_med=t.median() - bg.median(), delta_p10=t.quantile(.1) - bg.quantile(.1))


def run_summary(eval_: bool):
    rows = ROWS if not eval_ else rows_for(True)                                      # freeze check first
    d = pd.read_parquet(RES / f"coherence_clips{'_eval' if eval_ else ''}.parquet")
    d = d[[day not in EXCLUDE_DAYS.get(a, ()) for a, day in zip(d.aviary, d.day)]]
    out = []
    for sp, av in rows:
        spec, b = count.C.SPECIES[sp], BANDS[sp]
        g = d[d.aviary == av]
        tgt = set(count.target_files(av, spec, MIN_CONF).File)
        heard = set(count.target_files(av, spec, 0.0).File)
        is_t, is_bg = g.file.isin(tgt), ~g.file.isin(heard)
        base = dict(species=sp, aviary=av, band=f"{b[0]}-{b[1]}", diffuse_theory=diffuse(*b), N=np.nan if eval_ else TRUTH[sp][av])
        out.append(dict(base, day="all", **stats(g[is_t][f"coh_{sp}"], g[is_bg][f"coh_{sp}"]),
                        lvl_target_med=g[is_t][f"lvl_{sp}"].median(), lvl_bg_med=g[is_bg][f"lvl_{sp}"].median()))
        for day in sorted(g.day.unique()):
            m = g.day == day
            out.append(dict(base, day=day, **stats(g[is_t & m][f"coh_{sp}"], g[is_bg & m][f"coh_{sp}"]),
                            lvl_target_med=g[is_t & m][f"lvl_{sp}"].median(), lvl_bg_med=g[is_bg & m][f"lvl_{sp}"].median()))
    s = pd.DataFrame(out)
    s.to_csv(RES / f"coherence{'_eval' if eval_ else ''}.csv", index=False, float_format="%.4g")
    if eval_:
        return print(s.drop(columns="N").to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    rho = []
    for sp, g in s[s.day != "all"].groupby("species", sort=False):
        for col in ("delta_med", "delta_p10", "coh_med", "coh_p10"):
            r = spearmanr(g[col], g.N) if g.N.nunique() > 1 else (np.nan, np.nan)
            rho.append(dict(species=sp, level="day", feature=col, n_days=len(g), n_aviaries=g.aviary.nunique(),
                            rho=r[0], p=r[1], note="" if g.N.nunique() > 1 else "N constant (one stereo dev aviary)"))
    # supplementary: every dev species x stereo aviary with >= MIN_CLIPS detected clips, wide band
    pairs = pd.read_csv(ROOT / "approaches/archived/custom_3/pairs.csv")
    pairs = pairs[pairs.aviary.isin(AVIARIES) & pairs.aria_label.notna()]
    pr = []
    for r in pairs.itertuples():
        det = count.detections(r.aviary)
        labels = [r.aria_label, *count.C.SPECIES["flamingo"]["aria_like"]] if r.aria_label == "Greater Flamingo" else [r.aria_label]
        t = set(det[det.Species.isin(labels) & (det.Confidence >= MIN_CONF)].File)
        h = set(det[det.Species.isin(labels)].File)
        g = d[d.aviary == r.aviary]
        if len(t) < MIN_CLIPS:
            continue
        st = stats(g[g.file.isin(t)].coh_wide, g[~g.file.isin(h)].coh_wide)
        pr.append(dict(aviary=r.aviary, species=r.species, aria_label=r.aria_label, N=r.count, is_target=r.is_target,
                       n_target=st["n_target"], coh_med=st["coh_med"], delta_med=st["delta_med"], delta_p10=st["delta_p10"]))
    pr = pd.DataFrame(pr)
    pr.to_csv(RES / "coherence_pairs.csv", index=False, float_format="%.4g")
    for col in ("delta_med", "delta_p10", "coh_med"):
        r = spearmanr(pr[col], pr.N)
        rho.append(dict(species="all dev species (wide band)", level="species x aviary", feature=col, n_days=np.nan,
                        n_aviaries=pr.aviary.nunique(), rho=r[0], p=r[1], note=f"{len(pr)} pairs >= {MIN_CLIPS} clips"))
    rho = pd.DataFrame(rho)
    rho.to_csv(RES / "coherence_rho.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 250)
    print(s.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(pr.sort_values(["aviary", "N"]).to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(rho.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["clips", "summary"])
    ap.add_argument("--eval", action="store_true", help="stereo eval target rows; needs the freeze record (WP-C5-06)")
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    (run_clips if a.step == "clips" else run_summary)(a.eval)

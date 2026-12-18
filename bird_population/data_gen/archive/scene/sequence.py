#!/usr/bin/env python3
"""When an individual calls: bouts as a Poisson process, calls inside a bout with real spacing and a call-type grammar.

    within bouts   from the Xeno-Canto snippets: onset = window start (ms, file name) + sample offset. A gap <= G_S
                   (2 s) continues the bout. Gives the call-to-call interval distribution, calls per bout and the
                   first-order Markov chain over the k-means call types ("grammar").
                   Caveat: the snippets come from ARIA-positive 3 s windows, so pauses between bouts are censored
                   and do not come from here.
    between bouts  from the corpus: per dev aviary the ARIA bout rate (6 s gap, ablation stage 1). ARIA merges
                   overlapping bouts of different birds and hears only part of the calls, so the rate per bird is
                   found by simulation: the bird bout rate lam for which the simulated aviary (N birds, the aviary's
                   real clip schedule, calls heard with ARIA's detection rate from detect.py) shows ARIA's bout rate.
                   One lam per dev aviary. Their spread shows whether "bouts per bird" is a constant at all.

    $PY scene/sequence.py fit        -> scene/sequence_<species>.json (flamingo, quelea, hadada)
    $PY scene/sequence.py check      gaps between bout starts, simulated (fitted lam) vs ARIA, KS per dev aviary
                                     -> data_gen/archive/results/sequence_check.csv
    events(individual, t0, t1, params, rng) -> DataFrame onset_s, call_type, bout
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import config as C  # noqa: E402

G_S = 2.0
CORPUS_GAP_S = 6.0                                    # feature_builder DEFAULT_BOUT_GAP_SECONDS
ABL = C.APPR / "ablation/runs/_shared/clips_aria"
ABL_NAME = {"flamingo": "flamingo", "quelea": "quelea", "hadada": "ibis"}
DEV_N = {"flamingo": {"dev_aviary_2": 107, "dev_aviary_4": 161, "dev_aviary_5": 52, "dev_aviary_6": 52},
         "quelea": {"dev_aviary_1": 153, "dev_aviary_3": 61}, "hadada": {"dev_aviary_2": 6, "dev_aviary_4": 4}}
CLIP_S = 2.75


def onset(path: str) -> float:
    m = re.search(r"_(\d{7})_(\d+)\.wav$", path)
    return int(m.group(1)) / 1000 + int(m.group(2)) / C.SR


def within(sp: str) -> dict:
    d = pd.read_csv(C.XC / "snippets" / sp / "snippets.csv")
    d["t"] = d.path.map(onset)
    gaps, lengths = [], []
    for _, g in d.sort_values("t").groupby("recording"):
        dt = np.diff(g.t.to_numpy())
        dt = dt[dt > 0]
        gaps += list(dt[dt <= G_S])
        new = np.r_[True, dt > G_S] if len(dt) else np.array([True])
        lengths += list(np.diff(np.r_[np.flatnonzero(new), len(new)]))
    t = pd.read_parquet(C.WORK / "snippets.parquet").query("species == @sp and split != 'inat'")
    t = t.assign(t=t.path.map(onset)).sort_values(["recording", "t"])
    T = np.ones((C.N_TYPES, C.N_TYPES))                                       # Laplace
    for _, g in t.groupby("recording"):
        ct, tt = g.call_type.to_numpy(), g.t.to_numpy()
        for a, b, dt in zip(ct[:-1], ct[1:], np.diff(tt)):
            if 0 < dt <= G_S:
                T[a, b] += 1
    lengths = np.minimum(lengths, 60)
    return dict(interval_q=np.quantile(gaps, np.linspace(0, 1, 101)).round(4).tolist(),
                bout_len_pmf=(np.bincount(lengths, minlength=61)[1:] / len(lengths)).round(5).tolist(),
                transitions=(T / T.sum(1, keepdims=True)).round(4).tolist(),
                n_intervals=len(gaps), n_bouts=len(lengths))


def bouts_from_positive(start_s: np.ndarray, positive: np.ndarray) -> int:
    """bout starts as feature_builder counts them: a positive clip more than CORPUS_GAP_S after the last positive one"""
    t = start_s[positive]
    return int(len(t) and 1 + (np.diff(np.sort(t)) > CORPUS_GAP_S + CLIP_S).sum())


def events(ind: dict, t0: float, t1: float, p: dict, rng: np.random.Generator, lam_per_h: float,
           bout_scale: float = 1.0, episodes: np.ndarray | None = None, extra_starts=(), keep=None) -> pd.DataFrame:
    """one individual between t0 and t1 seconds; lam_per_h = its bout rate before the activity factor.
    bout_scale stretches the calls per bout (XC bouts are censored, S-04); episodes (E, 2) restricts bout starts to
    active periods with the same mean rate (clustered bouts, S-04 hadada); extra_starts = chorus entries (S-05);
    keep(t) -> probability a bout starting at t is kept (S-10 day profile, lam_per_h is then the peak rate)."""
    rate = lam_per_h * ind.get("a", 1.0) / 3600
    if episodes is not None and len(episodes):
        ep = np.clip(episodes, t0, t1)
        ep = ep[ep[:, 1] > ep[:, 0]]
        active = (ep[:, 1] - ep[:, 0]).sum()
        n_b = rng.poisson(rate * (t1 - t0)) if active > 0 else 0
        k = rng.choice(len(ep), n_b, p=(ep[:, 1] - ep[:, 0]) / active) if n_b else np.array([], int)
        starts = ep[k, 0] + rng.uniform(size=n_b) * (ep[k, 1] - ep[k, 0])
    else:
        starts = rng.uniform(t0, t1, rng.poisson(rate * (t1 - t0)))
    if keep is not None:
        starts = starts[rng.uniform(size=len(starts)) < keep(starts)]
    starts = np.sort(np.r_[starts, np.asarray(extra_starts, float)])
    pmf, iq = np.array(p["bout_len_pmf"]), np.array(p["interval_q"])
    T = np.array(p["transitions"])
    pref = np.array([ind.get(f"p_type{k}", 1 / C.N_TYPES) for k in range(C.N_TYPES)])
    rows = []
    for b, s in enumerate(starts):
        n = max(1, int(round((rng.choice(len(pmf), p=pmf / pmf.sum()) + 1) * bout_scale)))
        t, ct = s, rng.choice(C.N_TYPES, p=pref / pref.sum())
        for _ in range(n):
            if t >= t1:
                break
            if t >= t0:
                rows.append((t, int(ct), b))
            t += float(np.interp(rng.uniform(), np.linspace(0, 1, len(iq)), iq))
            w = T[ct] * pref                                                    # species grammar x individual preference
            ct = rng.choice(C.N_TYPES, p=w / w.sum())
    return pd.DataFrame(rows, columns=["onset_s", "call_type", "bout"])


def simulate_aviary(sp: str, n: int, sched: np.ndarray, p: dict, lam: float, p_det: float, rng) -> int:
    """ARIA-like bout count of n identical-rate birds on the real clip schedule (seconds from the first clip)"""
    t0, t1 = sched.min(), sched.max() + CLIP_S
    on = np.concatenate([events({}, t0, t1, p, rng, lam).onset_s.to_numpy() for _ in range(n)])
    on = on[rng.uniform(size=len(on)) < p_det]
    idx = np.searchsorted(sched, on, side="right") - 1
    ok = (idx >= 0) & (on - sched[np.clip(idx, 0, None)] < CLIP_S)
    pos = np.zeros(len(sched), bool); pos[idx[ok]] = True
    return bouts_from_positive(sched, pos)


def fit() -> None:
    det = pd.read_csv(C.RESULTS / "detector.csv").query("cond == 'aviary' and version == 'real' and source == 'xc'")
    for sp in ("flamingo", "quelea", "hadada"):
        p = within(sp)
        p_det = float(det.set_index("species").det_rate[sp])
        aviaries, rng = {}, np.random.default_rng(0)
        for av, n in DEV_N[sp].items():
            d = pd.read_parquet(ABL / ABL_NAME[sp] / f"{av}.parquet")
            d = d[d.segment.astype(str) == "0"] if "segment" in d else d
            day = d.day.value_counts().index[0]                               # one recording day keeps the fit fast
            g = d[d.day == day].sort_values("start")
            sched = ((g.start - g.start.min()).dt.total_seconds()).to_numpy()
            target = int(g.bout_start.sum())
            hours = len(g) * CLIP_S / 3600
            lo, hi = 1e-3, 200.0
            for _ in range(18):                                               # bisection in log space
                mid = np.sqrt(lo * hi)
                sim = np.mean([simulate_aviary(sp, n, sched, p, mid, p_det, rng) for _ in range(2)])
                lo, hi = (mid, hi) if sim < target else (lo, mid)
            aviaries[av] = dict(n=n, day=day, clips=len(g), aria_bouts=target, aria_bouts_per_recorded_h=round(target / hours, 2),
                                lam_bouts_per_bird_h=round(float(np.sqrt(lo * hi)), 4))
        lams = [v["lam_bouts_per_bird_h"] for v in aviaries.values()]
        p.update(p_det=p_det, gap_s=G_S, corpus_gap_s=CORPUS_GAP_S, aviaries=aviaries,
                 lam_bouts_per_bird_h=float(np.median(lams)), lam_spread=[min(lams), max(lams)],
                 source={"within": "data/synthetic_dev/snippets (XC), snippets.parquet call types",
                         "between": "approaches/ablation/runs/_shared/clips_aria (ARIA, 6 s bouts), dev aviaries, one day each",
                         "p_det": "data_gen/archive/results/detector.csv (real calls, aviary background)"})
        (HERE / f"sequence_{sp}.json").write_text(json.dumps(p, indent=1))
        q = np.array(p["interval_q"])
        print(f"{sp:9s} intervals n={p['n_intervals']} median {q[50]:.2f}s · bouts n={p['n_bouts']} mean len "
              f"{np.dot(np.arange(1, 61), p['bout_len_pmf']):.1f} · p_det {p_det:.2f} · lam per bird/h "
              + ", ".join(f"{av.split('_')[-1]}:{v['lam_bouts_per_bird_h']}" for av, v in aviaries.items()), flush=True)


def bout_gaps(sched: np.ndarray, pos: np.ndarray) -> np.ndarray:
    t = np.sort(sched[pos])
    starts = t[np.r_[True, np.diff(t) > CORPUS_GAP_S + CLIP_S]] if len(t) else t
    return np.diff(starts)


def check() -> None:
    from scipy.stats import ks_2samp
    det = pd.read_csv(C.RESULTS / "detector.csv").query("cond == 'aviary' and version == 'real' and source == 'xc'")
    rows = []
    for sp in ("flamingo", "quelea", "hadada"):
        p = json.loads((HERE / f"sequence_{sp}.json").read_text())
        rng = np.random.default_rng(1)
        for av, a in p["aviaries"].items():
            d = pd.read_parquet(ABL / ABL_NAME[sp] / f"{av}.parquet")
            g = d[(d.segment.astype(str) == "0") & (d.day == a["day"])].sort_values("start")
            sched = ((g.start - g.start.min()).dt.total_seconds()).to_numpy()
            real = bout_gaps(sched, g.positive.to_numpy())
            t0, t1 = sched.min(), sched.max() + CLIP_S
            on = np.concatenate([events({}, t0, t1, p, rng, a["lam_bouts_per_bird_h"]).onset_s.to_numpy() for _ in range(a["n"])])
            on = on[rng.uniform(size=len(on)) < p["p_det"]]
            idx = np.searchsorted(sched, on, side="right") - 1
            ok = (idx >= 0) & (on - sched[np.clip(idx, 0, None)] < CLIP_S)
            pos = np.zeros(len(sched), bool); pos[idx[ok]] = True
            sim = bout_gaps(sched, pos)
            ks = ks_2samp(real, sim) if len(real) > 1 and len(sim) > 1 else None
            rows.append(dict(species=sp, aviary=av, n=a["n"], real_gaps=len(real), sim_gaps=len(sim),
                             real_median_s=float(np.median(real)) if len(real) else np.nan,
                             sim_median_s=float(np.median(sim)) if len(sim) else np.nan,
                             real_positive_share=float(g.positive.mean()), sim_positive_share=float(pos.mean()),
                             ks=ks.statistic if ks else np.nan, ks_p=ks.pvalue if ks else np.nan))
    r = pd.DataFrame(rows).round(4)
    r.to_csv(C.RESULTS / "sequence_check.csv", index=False)
    print(r.to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fit", "check"])
    {"fit": fit, "check": check}[ap.parse_args().step]()

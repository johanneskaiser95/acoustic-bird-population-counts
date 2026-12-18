#!/usr/bin/env python3
"""Prediction intervals for the main variant and their coverage (WP-C7-05).

base        day bootstrap of the target (hour blocks when the target is a single day)
            x bootstrap of the calibration aviaries (each with its own day bootstrap) -> gain
            x bootstrap of the synthetic XC aviaries -> shape theta
calibrated  base x exp(eps), eps ~ N(0, sigma^2 (1 + 1/n_cal)). Resampling cannot see the
            dominant error -- an aviary whose per-bird rate sits off the curve -- and 1-3
            calibration aviaries cannot estimate it, so sigma is the synthetic cross-portal
            RMSLE of the chosen curve (curves.choose()'s criterion); the 1/n_cal term is the
            gain's own error from n_cal such aviaries. On a synthetic portal sigma comes from
            the *other* portal (hadada: only iNat exists -> the XC fit residual).

Coverage: synthetic iNat / Obs.org aviaries (gain from the rest of that portal), dev aviaries
(LOO) and every dev day as its own target (gain from the other dev aviaries).

    ./uncertainty.py     -> results/coverage.csv, results/intervals.csv, results/intervals_dev.csv
"""
from __future__ import annotations
import multiprocessing as mp, os, re, zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np, pandas as pd

import curves as C
from devtest import chosen, shapes, theta
from features import CLIP, FEATURES, RES, real, synthetic
from shape import cap

B, B_THETA = 1000, 200
LEVELS = (80, 95)
HOUR = re.compile(r"rec_(d\d+)_(\d\d)_")


class Unit:
    """Resampling view of one target: an aviary (units = days) or one day (units = hour blocks)."""

    def __init__(self, av, feat):
        self.av, self.feat, self.day, self.N, self.name, self.keys = av, feat, None, av.N, av.name, av.days

    def value(self, keys=None) -> float:
        keys = self.keys if keys is None else keys
        if self.day is None:
            return self.av.value(self.feat, keys)
        spec = FEATURES[self.feat]
        if isinstance(spec, str):                                    # CWR of one day on resampled hours, anchored to stage 2
            sc, nf = hour_det(self.av, self.day)
            asc, anf = self.av.det_days()
            return float(self.av.base[spec] * (sum(sc[k] for k in keys) / sum(nf[k] for k in keys))
                         / (sum(asc.values()) / sum(anf.values())))
        stat = spec[0]                                               # one day: aviary- and day-type statistics coincide
        return float(np.median([CLIP[stat](np.concatenate([h[k] for k in keys])) for h in self.hours]))

    def draw(self, rng) -> float:
        return self.value(list(rng.choice(self.keys, len(self.keys))))


def hour_counts(av, day):
    """Per seed: hour -> clip counts of one day (re-read, the Aviary keeps only day arrays)."""
    from features import REAL_CLIPS
    key = C.SPECIES[av.species]["key"]
    out = []
    for k in C.SEEDS:
        d = pd.read_csv(REAL_CLIPS / f"{key}_seed{k}" / f"clips_{av.name}.csv")
        m = d.file.str.extract(HOUR); d = d[m[0] == day]; h = m.loc[d.index, 1]
        out.append({hh: g["count"].to_numpy(float) for hh, g in d.groupby(h)})
    return out


def hour_det(av, day):
    d = pd.read_csv(av._det, usecols=["File", "Species", "Confidence"])
    m = d.File.str.extract(HOUR); d = d[m[0] == day].assign(h=m.loc[m[0] == day, 1])
    t = d[d.Species.str.lower() == av._aria]
    sc = t.groupby("h").Confidence.sum().to_dict(); nf = d.groupby("h").File.nunique().to_dict()
    return {k: sc.get(k, 0.0) for k in nf}, nf


def day_unit(av, feat, day) -> Unit:
    u = Unit.__new__(Unit)
    u.av, u.feat, u.day, u.N, u.name = av, feat, day, av.N, f"{av.name}/{day}"
    u.hours = hour_counts(av, day)
    u.keys = sorted(set.intersection(*[set(h) for h in u.hours]))
    if isinstance(FEATURES[feat], str):
        u.keys = [k for k in u.keys if k in hour_det(av, day)[1]]
    return u


def theta_pool(sp: str) -> np.ndarray:
    """Shape refits on bootstrap resamples of the donor's XC aviaries."""
    cfg, c = C.SPECIES[sp], chosen(sp)
    if c == "lin0":
        return np.array([np.nan])
    avs = synthetic(cfg["donor"], C.FIT_SPLIT)
    f = np.array([a.value(cfg["main"]) for a in avs]); n = np.array([a.N for a in avs], float)
    rng = np.random.default_rng(zlib.crc32(sp.encode()))
    out = []
    for _ in range(B_THETA):
        i = rng.integers(0, len(n), len(n))
        out.append(C.fit_shape(c, f[i], n[i], cap(cfg["donor"]))[0] if len(set(n[i])) >= 2 else theta(sp, cfg["main"], c))
    return np.array(out)


def sigma(sp: str, split: str | None) -> float:
    s = shapes(); r = s[(s.target == sp) & (s.feature == C.SPECIES[sp]["main"]) & s.chosen].iloc[0]
    if split is None:
        return float(r.crit)
    other = [p for p in C.STABILITY_SPLITS if p != split and np.isfinite(r.get(f"rmsle_{p}", np.nan))]
    return float(r[f"rmsle_{other[0]}"]) if other else float(r.rmsle_xc)


def interval(job):
    sp, target, cals, pool, sig, test = job
    cfg, c = C.SPECIES[sp], chosen(sp)
    K = cap(cfg["donor"]); th0 = theta(sp, cfg["main"], c)
    fc = np.array([u.value() for u in cals]); nc = np.array([u.N for u in cals], float)
    s0, _ = C.fit_scale(c, fc, nc, th0, K)
    point = float(np.round(C.predict(c, target.value(), th0, s0, K)))
    rng = np.random.default_rng(zlib.crc32(f"{sp}|{target.name}|{test}".encode()))
    base = np.empty(B)
    for b in range(B):
        th = pool[b % len(pool)]
        i = rng.integers(0, len(cals), len(cals))
        s, _ = C.fit_scale(c, np.array([cals[j].draw(rng) for j in i]), nc[i], th, K)
        base[b] = C.predict(c, target.draw(rng), th, s, K)
    cal = base * np.exp(rng.normal(0, sig * np.sqrt(1 + 1 / len(cals)), B))
    row = dict(target=sp, test=test, unit=target.name, N=target.N, point=point, curve=c, sigma=sig, n_cal=len(cals))
    out = []
    for ver, d in (("base", base), ("calibrated", np.clip(cal, C.N_MIN, K))):
        r = dict(row, version=ver)
        for L in LEVELS:
            lo, hi = np.percentile(d, [(100 - L) / 2, 100 - (100 - L) / 2])
            r |= {f"lo{L}": lo, f"hi{L}": hi, f"cov{L}": bool(lo <= target.N <= hi), f"relw{L}": (hi - lo) / target.N}
        out.append(r)
    return out


def jobs():
    js = []
    for sp, cfg in C.SPECIES.items():
        feat, pool = cfg["main"], theta_pool(sp)
        for split in C.STABILITY_SPLITS:                                    # synthetic: gain from the rest of the portal
            avs = [Unit(a, feat) for a in synthetic(cfg["donor"], split)]
            for i, t in enumerate(avs):
                js.append((sp, t, [u for j, u in enumerate(avs) if j != i], pool, sigma(sp, split), f"synthetic {split}"))
        avs = [Unit(a, feat) for a in real(sp)]
        for i, t in enumerate(avs):                                         # dev: LOO aviary, then each of its days
            cals = [u for j, u in enumerate(avs) if j != i]
            js.append((sp, t, cals, pool, sigma(sp, None), "dev aviary"))
            js += [(sp, day_unit(t.av, feat, d), cals, pool, sigma(sp, None), "dev day") for d in t.av.days]
    return js


def main():
    js = jobs()                                                             # shapes cached before the fork
    with ProcessPoolExecutor(min(24, os.cpu_count()), mp_context=mp.get_context("fork")) as ex:
        rows = [r for rs in ex.map(interval, js) for r in rs]
    d = pd.DataFrame(rows); d.to_csv(RES / "intervals.csv", index=False)
    d[d.test == "dev aviary"].rename(columns={"unit": "aviary"}).to_csv(RES / "intervals_dev.csv", index=False)
    cov = []
    for (sp, test, ver), g in d.groupby(["target", "test", "version"], sort=False):
        cov.append(dict(target=sp, test=test, version=ver, n=len(g), **{f"coverage{L}": g[f"cov{L}"].mean() for L in LEVELS},
                        **{f"median_relwidth{L}": g[f"relw{L}"].median() for L in LEVELS}, sigma=g.sigma.iloc[0]))
    cov = pd.DataFrame(cov); cov.to_csv(RES / "coverage.csv", index=False)
    pd.set_option("display.width", 250)
    print(cov.round(3).to_string(index=False))
    print(d[d.test == "dev aviary"][["target", "unit", "N", "point", "version", "lo80", "hi80", "lo95", "hi95"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Shape per curve x feature on the synthetic XC aviaries, stability on iNat / Obs.org (WP-C7-03).

Another portal is the one place where "same N, different recordings, different gain"
is known exactly -- the synthetic analogue of synthetic -> real. The shape is fixed
from XC, only the gain is refitted per portal (the metric of curves.choose()).

    ./shape.py      -> results/shape_fit.csv
"""
from __future__ import annotations
import numpy as np, pandas as pd

import curves as C
from features import RES, SYN_SPLITS, feats, synthetic


def data(donor: str, feat: str, split: str):
    avs = synthetic(donor, split)
    f = np.array([a.value(feat) for a in avs]); n = np.array([a.N for a in avs], float)
    ok = np.isfinite(f)
    return f[ok], n[ok]


def cap(donor: str) -> float:
    return C.CAP_FACTOR * max(a.N for s in SYN_SPLITS for a in synthetic(donor, s))


def fit_all() -> pd.DataFrame:
    rows = []
    for sp, cfg in C.SPECIES.items():
        d, K = cfg["donor"], cap(cfg["donor"])
        for feat in feats(sp):
            f, n = data(d, feat, C.FIT_SPLIT)
            rho = C.informative(f, n)
            stab = {s: data(d, feat, s) for s in C.STABILITY_SPLITS if len(synthetic(d, s))}
            crit, block = {}, []
            for c in C.CURVES:
                th, s_xc, e_xc = C.fit_shape(c, f, n, K)
                r = dict(target=sp, donor=d, feature=feat, main=feat == cfg["main"], curve=c, theta=th, s_xc=s_xc,
                         rmsle_xc=e_xc, rho_xc=rho, cap=K)
                errs = []
                for s, (fs, ns) in stab.items():
                    g, L = C.fit_scale(c, fs, ns, th, K)
                    p = C.predict(c, fs, th, g, K)
                    r |= {f"rmsle_{s}": float(np.sqrt(L / len(ns))), f"medrel_{s}": float(np.median(np.abs(p - ns) / ns)),
                          f"gain_{s}": g / s_xc, f"theta_free_{s}": C.fit_shape(c, fs, ns, K)[0]}
                    errs.append(r[f"rmsle_{s}"])
                r["crit"] = crit[c] = float(np.mean(errs))
                block.append(r)
            ch = C.choose(crit, rho)
            rows += [r | {"chosen": r["curve"] == ch} for r in block]
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = fit_all(); t.to_csv(RES / "shape_fit.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    cols = ["target", "feature", "curve", "theta", "rho_xc", "rmsle_xc", "rmsle_eval", "rmsle_test", "medrel_eval", "medrel_test",
            "gain_eval", "gain_test", "theta_free_eval", "theta_free_test", "crit", "chosen"]
    print(t[[c for c in cols if c in t]].round(3).to_string(index=False))

#!/usr/bin/env python3
"""dev-LOO with the synthetic shape and one dev gain, against a free fit, and the edges (WP-C7-04).

The free fit (shape and gain from the 3 remaining dev aviaries) shows what the extra
parameter costs on 3 points; for quelea and ibis LOO leaves one point, so only the gain
is identifiable there. Edges: dev 52/52/107 -> 161, and synthetic stand-ins for the
eval edges (11 and 195) -- XC with 11/195 held out of the shape fit, and the iNat /
Obs.org portals with the gain from their mid-range aviaries.

    ./devtest.py      -> results/dev.csv, results/extrapolation.csv, predictions.csv (dev rows)
"""
from __future__ import annotations
from functools import lru_cache

import numpy as np, pandas as pd

import curves as C
from features import HERE, RES, SYN_SPLITS, feats, real, synthetic
from shape import cap, data, fit_all

MID = (45, 161)                    # the dev calibration range, used for the synthetic edge test
LOW, HIGH = 20, 175                # synthetic edges: N <= 20 (eval_4: 11), N >= 175 (eval_8: 195)


@lru_cache(maxsize=None)
def shapes() -> pd.DataFrame:
    return fit_all()


def theta(sp: str, feat: str, curve: str) -> float:
    s = shapes(); return float(s[(s.target == sp) & (s.feature == feat) & (s.curve == curve)].theta.iloc[0])


def chosen(sp: str) -> str:
    s = shapes(); return str(s[(s.target == sp) & (s.feature == C.SPECIES[sp]["main"]) & s.chosen].curve.iloc[0])


def loo_one(curve, f, n, h, th, K, mode):
    m = np.arange(len(n)) != h
    if mode == "sim_shape":
        s, _ = C.fit_scale(curve, f[m], n[m], th, K); t = th
    elif mode == "free_fit":
        if m.sum() < (1 if curve == "lin0" else 3):
            return np.nan, np.nan, np.nan
        t, s, _ = C.fit_shape(curve, f[m], n[m], K)
    else:                                                    # the reference recipe: mean of per-aviary rates
        s, t = float(np.mean(f[m] / n[m])), np.nan
    return float(np.round(C.predict(curve, f[h], t, s, K))), t, s


def dev_loo() -> pd.DataFrame:
    rows = []
    for sp, cfg in C.SPECIES.items():
        avs, K = real(sp), cap(cfg["donor"])
        n = np.array([a.N for a in avs], float)
        for feat in feats(sp):
            f = np.array([a.value(feat) for a in avs])
            for curve in C.CURVES:
                th = theta(sp, feat, curve)
                for mode in ("sim_shape", "free_fit") + (("reference",) if curve == "lin0" else ()):
                    for h, a in enumerate(avs):
                        p, t, s = loo_one(curve, f, n, h, th, K, mode)
                        rows.append(dict(target=sp, feature=feat, main=feat == cfg["main"], curve=curve, mode=mode,
                                         chosen=curve == chosen(sp) and feat == cfg["main"] and mode == "sim_shape",
                                         aviary=a.name, N=a.N, f=f[h], theta=t, gain=s, pred=p, abs_err=abs(p - a.N),
                                         rel_err=abs(p - a.N) / a.N))
    return pd.DataFrame(rows)


def edges() -> pd.DataFrame:
    rows, sp = [], "Greater flamingo"
    cfg = C.SPECIES[sp]; K = cap(cfg["donor"])
    avs = real(sp); n = np.array([a.N for a in avs], float)
    for feat in feats(sp):
        f = np.array([a.value(feat) for a in avs])
        cal, tgt = n < 150, n >= 150                         # dev: 52/52/107 -> 161
        fx, nx = data(cfg["donor"], feat, "dev")
        hold = np.isin(nx, (11, 195))                        # XC: shape without 11/195, gain from 52/107/161
        for curve in C.CURVES:
            th = theta(sp, feat, curve)
            s, _ = C.fit_scale(curve, f[cal], n[cal], th, K)
            case = [("dev 52/52/107 -> 161", "sim_shape", f[tgt], n[tgt], C.predict(curve, f[tgt], th, s, K))]
            if curve != "lin0":
                t2, s2, _ = C.fit_shape(curve, f[cal], n[cal], K)
                case.append(("dev 52/52/107 -> 161", "free_fit", f[tgt], n[tgt], C.predict(curve, f[tgt], t2, s2, K)))
            th_x = C.fit_shape(curve, fx[~hold], nx[~hold], K)[0]
            mid = ~hold & (nx >= MID[0]) & (nx <= MID[1])
            s, _ = C.fit_scale(curve, fx[mid], nx[mid], th_x, K)
            case.append(("synthetic XC, 11/195 held out", "sim_shape", fx[hold], nx[hold], C.predict(curve, fx[hold], th_x, s, K)))
            for split in C.STABILITY_SPLITS:
                fs, ns = data(cfg["donor"], feat, split)
                mid = (ns >= MID[0]) & (ns <= MID[1]); out = (ns <= LOW) | (ns >= HIGH)
                s, _ = C.fit_scale(curve, fs[mid], ns[mid], th, K)
                case.append((f"synthetic {split}, gain from N {MID[0]}-{MID[1]}", "sim_shape", fs[out], ns[out],
                             C.predict(curve, fs[out], th, s, K)))
            for name, mode, ff, nn, pp in case:
                for fi, ni, pi in zip(ff, nn, np.round(pp)):
                    rows.append(dict(target=sp, feature=feat, curve=curve, mode=mode, case=name, N=int(ni), f=fi, pred=pi,
                                     err=pi - ni, rel_err=abs(pi - ni) / ni, edge="low" if ni <= LOW else "high"))
    return pd.DataFrame(rows)


def write_predictions(d: pd.DataFrame) -> pd.DataFrame:
    """Unified format (summary_schema.COLS), dev rows = LOO. Intervals from uncertainty.py when present."""
    iv = RES / "intervals_dev.csv"
    iv = pd.read_csv(iv) if iv.exists() else None
    rows = []
    for sp, cfg in C.SPECIES.items():
        for var, curve in [("main", chosen(sp)), *[(f"curve_{c}", c) for c in C.CURVES]]:
            g = d[(d.target == sp) & (d.feature == cfg["main"]) & (d.curve == curve) & (d["mode"] == "sim_shape")]
            th = theta(sp, cfg["main"], curve)
            desc = f"{curve}" + ("" if curve == "lin0" else f"(theta={th:.3g} synthetic {cfg['donor']})") + f" on {cfg['main']}, gain from dev (LOO)"
            for r in g.itertuples():
                lo = hi = lo80 = hi80 = np.nan
                if iv is not None and var == "main":
                    q = iv[(iv.aviary == r.aviary) & (iv.target == sp) & (iv.version == "calibrated")]
                    if len(q):
                        lo, hi, lo80, hi80 = q[["lo95", "hi95", "lo80", "hi80"]].iloc[0].round(1)
                rows.append(dict(aviary_id=r.aviary, species=sp, split="dev", level="aviary", day=None,
                                 predicted_count=int(r.pred), lo95=lo, hi95=hi, seed=None, variant=var, method=desc,
                                 lo80=lo80, hi80=hi80))
    p = pd.DataFrame(rows)
    p.to_csv(HERE / "predictions.csv", index=False)
    return p


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    d = dev_loo(); d.to_csv(RES / "dev.csv", index=False)
    s = d.groupby(["target", "feature", "curve", "mode"], sort=False).agg(loo_mae=("abs_err", "mean"), preds=("pred", lambda x: "/".join(f"{v:.0f}" for v in x)),
                                                                    chosen=("chosen", "any")).reset_index()
    print(s.round(2).to_string(index=False))
    e = edges(); e.to_csv(RES / "extrapolation.csv", index=False)
    print(e.pivot_table(index=["feature", "curve", "mode"], columns=["case", "N"], values="pred").to_string())
    write_predictions(d)

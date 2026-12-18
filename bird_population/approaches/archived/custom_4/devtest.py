#!/usr/bin/env python3
"""Dev test without calibration (WP-C4-06): every dev target row is a pure test.

Aviary level: the M0-M3 fits of callers.py on the pre-registered input (poisson
observation stage). Variant "scaled" adds exactly one dev parameter: a global
rate r = N_hat / N averaged over the other seven dev rows (all species, LOO),
prediction N_hat / r -- does the model get the shape right and only miss the
scale? Day level: the main model (M3) once per aviary x day, the only
repeated-measurement unit available (19 dev aviary-days).

    ./devtest.py [--refit]  -> results/dev.csv, results/fig_profiles_dev.png, predictions.csv (split=dev);
                               day fits cached in results/dev_days_fits.csv (--refit redoes them)
"""
from __future__ import annotations
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from callers import RES, fit_all
from series import HERE, SPECIES, load, rows

INPUT, MAIN = "poisson", "M3"
COLS = ["aviary_id", "species", "split", "level", "day", "predicted_count", "lo95", "hi95", "seed", "variant", "method"]


def loo_scale(d: pd.DataFrame) -> pd.DataFrame:
    """One global rate from the other dev rows; interval scaled with it (rate uncertainty ignored)."""
    out = d.copy()
    for m, g in d.groupby("model"):
        r = g.N_hat / g.N
        for i, x in g.iterrows():
            rb = float(r.drop(i).mean())
            out.loc[i, ["rate", "pred", "lo", "hi"]] = rb, max(round(x.N_hat / rb), 0), x.lo95 / rb, x.hi95 / rb
    return out


def pred_rows(d: pd.DataFrame, variant: str, level: str, pred="N_hat", lo="lo95", hi="hi95") -> list[dict]:
    meth = f"N-mixture {{m}} + poisson calls/caller, {'no calibration' if variant == 'nocal' else 'global rate LOO'}"
    return [dict(aviary_id=x.aviary, species=SPECIES[x.species]["common"], split="dev", level=level,
                 day=None if level == "aviary" else f"d{int(x.day)}", predicted_count=int(round(x[pred])), lo95=x[lo], hi95=x[hi],
                 seed=None, variant=f"{x.model}" + ("" if variant == "nocal" else "-scaled"), method=meth.format(m=x.model))
            for _, x in d.iterrows()]


def mae_table(d: pd.DataFrame, pred: str, lo: str, hi: str) -> pd.DataFrame:
    e = d.assign(err=(d[pred] - d.N).abs(), cov=(d[lo] <= d.N) & (d.N <= d[hi]))
    t = e.pivot_table(index="model", columns="species", values="err", aggfunc="mean")
    t["all"] = e.groupby("model").err.mean()
    t["coverage"] = e.groupby("model")["cov"].mean()
    return t


def main(refit: bool = False):
    pd.set_option("display.width", 250)
    c = pd.read_csv(RES / "calls_to_callers.csv")
    av = c[c.variant == INPUT].copy()
    sc = loo_scale(av)
    print("no calibration: MAE per species, coverage of the 95 % profile interval\n", mae_table(av, "N_hat", "lo95", "hi95").round(2))
    print("one global rate (LOO)\n", mae_table(sc, "pred", "lo", "hi").round(2))

    cache = RES / "dev_days_fits.csv"
    if refit or not cache.exists():
        days = [(a, sp, N, INPUT, MAIN, int(dd)) for a, sp, N in rows("dev") for dd in sorted(load(a, sp).day.unique())]
        fit_all(days)[0].sort_values(["species", "aviary", "day"]).to_csv(cache, index=False)
    dd = pd.read_csv(cache)
    rate = float((av[av.model == MAIN].N_hat / av[av.model == MAIN].N).mean())          # day level: all-dev rate of M3
    dd["pred_scaled"] = (dd.N_hat / rate).round().astype(int)
    print("day level", MAIN, "\n", dd[["aviary", "species", "N", "day", "N_hat", "lo95", "hi95", "rho", "lam", "pred_scaled"]].round(3))
    print(f"day-level MAE nocal {np.mean(np.abs(dd.N_hat - dd.N)):.2f}  coverage {((dd.lo95 <= dd.N) & (dd.N <= dd.hi95)).mean():.2f}")

    out = pd.concat([sc.rename(columns={"pred": "pred_scaled", "lo": "lo_scaled", "hi": "hi_scaled", "rate": "rate_loo"})
                     .assign(level="aviary"), dd.assign(level="day", rate_loo=rate)], ignore_index=True)
    out.drop(columns=["caller"]).to_csv(RES / "dev.csv", index=False)

    p = pred_rows(av, "nocal", "aviary") + pred_rows(sc, "scaled", "aviary", "pred", "lo", "hi") \
        + pred_rows(dd, "nocal", "day")
    pd.DataFrame(p, columns=COLS).to_csv(HERE / "predictions.csv", index=False)

    prof = np.load(RES / "profiles_dev.npz")
    fig, ax = plt.subplots(2, 4, figsize=(16, 7))
    for axi, (a, sp, N) in zip(ax.flat, rows("dev")):
        for m in ("M1", "M2", "M3"):
            Ns, ll = prof[f"{a}|{sp}|{INPUT}|{m}|None"]
            axi.plot(Ns, ll - ll.max(), label=m)
        axi.axvline(N, c="k", ls="--", lw=1); axi.axhline(-1.92, c="grey", lw=.5)
        axi.set(xscale="log", ylim=(-30, 1), title=f"{a} {sp} (N={N})", xlabel="N")
    ax[0, 0].legend(); ax[0, 0].set_ylabel("profile log-lik - max")
    fig.tight_layout(); fig.savefig(RES / "fig_profiles_dev.png", dpi=110)


if __name__ == "__main__":
    import sys
    main(refit="--refit" in sys.argv)

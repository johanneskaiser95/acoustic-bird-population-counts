#!/usr/bin/env python3
"""Check the N-mixture assumptions on the dev series before fitting (WP-C4-02).

Three things decide the model family: over-dispersion per hour (does a binomial
even fit inside an hour, or is beta-binomial needed), excess zeros per hour
(inactive phases -> zero-inflation), and the autocorrelation length L (how many
clips apart two counts must be to count as independent "visits"; L sets the
weight of each clip in the likelihood). L is measured on the residual after the
hourly mean, because M2/M3 model the hour and only the dependence left over
shrinks the information; raw and day x hour residual L are reported too. Dev only: the eval series are built
but not summarised before the freeze.

y = round(median over the 3 CRNN seeds), the integer count the model sees.

    ./dispersion.py   -> results/dispersion.csv, results/acf.csv, results/fig_dispersion.png
"""
from __future__ import annotations
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from series import HERE, load, rows

RES = HERE / "results"
MAXLAG, LMAX, RHO_MIN = 50, 500, 0.1
TBINS = np.array([0, 5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560])   # s, for the time-based ACF


def acf(y: np.ndarray, maxlag: int) -> np.ndarray:
    y = y - y.mean(); v = (y * y).mean()
    return np.array([(y[:-k] * y[k:]).mean() / v for k in range(1, maxlag + 1)])


def acf_time(y: np.ndarray, t: np.ndarray, bins=TBINS, max_pairs=200) -> np.ndarray:
    """Correlation of counts as a function of the time between clip starts, pairs up to max_pairs clips apart."""
    z = (y - y.mean()) / y.std()
    s, n = np.zeros(len(bins) - 1), np.zeros(len(bins) - 1)
    for k in range(1, max_pairs + 1):
        b = np.digitize(t[k:] - t[:-k], bins) - 1
        ok = (b >= 0) & (b < len(s))
        np.add.at(s, b[ok], (z[:-k] * z[k:])[ok]); np.add.at(n, b[ok], 1)
    return s / np.maximum(n, 1)


def corr_length(r: np.ndarray, lo: float = RHO_MIN) -> int:
    below = np.nonzero(r < lo)[0]
    return int(below[0] + 1) if len(below) else len(r) + 1


def thin_step(y: np.ndarray, hour: np.ndarray | None = None) -> int:
    """Label-free thinning step L: first lag with ACF < 0.1 of the residual after the hourly mean."""
    y = np.asarray(y, float)
    if hour is not None:
        y = y - pd.Series(y).groupby(np.asarray(hour)).transform("mean").values
    return corr_length(acf(y, min(LMAX, len(y) // 4)))


def main():
    RES.mkdir(exist_ok=True)
    disp, ac, fig_rows = [], [], []
    for a, sp, n in rows("dev"):
        d = load(a, sp)
        y = np.rint(d.crnn_count.values).astype(int)
        for h, g in d.assign(y=y).groupby("hour"):
            mu, var = g.y.mean(), g.y.var()
            disp.append(dict(aviary=a, species=sp, N=n, hour=h, n_clips=len(g), mean=mu, var=var,
                             vmr=var / mu if mu > 0 else np.nan, zero_frac=(g.y == 0).mean(),
                             zero_poisson=np.exp(-mu), zero_negbin=(mu / var) ** (mu ** 2 / (var - mu)) if var > mu > 0 else np.nan,
                             mean_raw=g.crnn_count.mean(), vmr_raw=g.crnn_count.var() / g.crnn_count.mean()))
        r = acf(y.astype(float), MAXLAG)
        rt = acf_time(y.astype(float), d.t.values)
        L = thin_step(y, d.hour.values)
        L_raw = corr_length(acf(y.astype(float), LMAX))
        L_dh = corr_length(acf(y - d.assign(y=y).groupby(["day", "hour"]).y.transform("mean").values, LMAX))
        mu, var = y.mean(), y.var()
        ac.append(dict(aviary=a, species=sp, N=n, n_clips=len(y), mean=mu, vmr=var / mu, zero_frac=(y == 0).mean(),
                       L=L, L_raw=L_raw, L_dayhour=L_dh, rho1=r[0], rho5=r[4], rho10=r[9], rho50=r[49],
                       **{f"rho_t{int(TBINS[i])}_{int(TBINS[i + 1])}s": v for i, v in enumerate(rt)},
                       median_dt=float(np.nanmedian(d.dt)), contiguous=1 - d.gap.mean()))
        fig_rows.append((a, sp, r))
        print(f"{a:13s} {sp:9s} mean {mu:6.2f} vmr {var / mu:5.2f} zeros {(y == 0).mean():.2f}  "
              f"rho1 {r[0]:.2f} rho10 {r[9]:.2f} rho50 {r[49]:.2f}  L(hour resid) {L}  L raw {L_raw}  L dayxhour {L_dh}", flush=True)
    disp, ac = pd.DataFrame(disp), pd.DataFrame(ac)
    disp.to_csv(RES / "dispersion.csv", index=False)
    ac.to_csv(RES / "acf.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for (a, sp), g in disp.groupby(["aviary", "species"], sort=False):
        lab = f"{a.replace('dev_aviary_', 'dev')} {sp}"
        ax[0].plot(g.hour, g.vmr, marker=".", label=lab)
        ax[1].plot(g.hour, g.zero_frac - g.zero_negbin, marker=".", label=lab)
    for a, sp, r in fig_rows:
        ax[2].plot(np.arange(1, MAXLAG + 1), r, label=f"{a.replace('dev_aviary_', 'dev')} {sp}")
    ax[0].axhline(1, c="k", lw=.5); ax[0].set(xlabel="hour", ylabel="var/mean of y", yscale="log", title="dispersion per hour")
    ax[1].axhline(0, c="k", lw=.5); ax[1].set(xlabel="hour", ylabel="zeros observed - neg.bin.", title="excess zeros per hour")
    ax[2].axhline(RHO_MIN, c="k", lw=.5, ls="--"); ax[2].set(xlabel="lag (clips)", ylabel="ACF", title="autocorrelation")
    ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(RES / "fig_dispersion.png", dpi=110)


if __name__ == "__main__":
    main()

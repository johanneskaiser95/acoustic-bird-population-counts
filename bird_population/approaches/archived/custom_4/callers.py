#!/usr/bin/env python3
"""Calls -> callers: which count does the N-mixture model see? (WP-C4-05)

The CRNN counts calls; the model needs calling birds, and a bird may call more
than once in a clip. Four inputs, each through M0-M3 on every dev target row:
  calls      y = round(count)                      (as if calls were callers)
  calls/k    y = round(count / k), k = mean count of the clips with count >= 0.5,
             label-free per aviary; for a sparse species (ibis, mostly one caller
             per active clip) that is calls per caller (1.25-1.31 known on dev), for a
             chorus it also counts co-callers, so k is too large there
  presence   y = ARIA target detection >= 0.3 (0/1) -> Royle-Nichols occupancy
  poisson    y = round(count), caller = 1 + Poisson(lam) calls, lam fitted jointly
Decision rule fixed before the dev fits (see the WP file): poisson, because it is
the only input that needs no external k, removes the bound N >= max(y), and
recovers N in simulation when the model holds; presence cannot identify N at one
site by construction. The dev numbers below are reported, not used to choose.

    ./callers.py      -> results/calls_to_callers.csv, results/profiles_dev.npz
"""
from __future__ import annotations
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import nmix
from dispersion import thin_step
from series import HERE, load, rows

RES = HERE / "results"
VARIANTS = {"calls": "plain", "calls/k": "plain", "presence": "presence", "poisson": "poisson"}


def inputs(d: pd.DataFrame) -> dict:
    y = np.rint(d.crnn_count.values).astype(int)
    k = float(d.crnn_count[d.crnn_count >= 0.5].mean())
    return {"calls": (y, np.nan), "calls/k": (np.rint(d.crnn_count.values / k).astype(int), k),
            "presence": (d.aria_det.values.astype(int), np.nan), "poisson": (y, np.nan)}


def run(job):
    a, sp, N, var, model, day = job
    d = load(a, sp)
    if day is not None:
        d = d[d.day == day]
    y, k = inputs(d)[var]
    L = thin_step(np.rint(d.crnn_count.values), d.hour.values)       # same clips, same dependence for every input
    f = nmix.fit(nmix.counts(y, d.hour.values, w=1.0 / L), model, VARIANTS[var])
    prof = f.pop("profile")
    return dict(aviary=a, species=sp, N=N, day=day, variant=var, k=k, L=L, n_clips=len(y), **f), prof


def fit_all(jobs, workers=8):
    out, profs = [], {}
    slow = lambda j: (j[3] == "poisson") * 10 + nmix.MODELS.index(j[4])          # longest first
    with ProcessPoolExecutor(min(workers, os.cpu_count())) as ex:
        for (r, prof), j in zip(ex.map(run, sorted(jobs, key=slow, reverse=True)), sorted(jobs, key=slow, reverse=True)):
            out.append(r)
            profs["|".join(map(str, j[:2] + j[3:]))] = np.vstack(prof)
            print(f"{r['aviary']:13s} {r['species']:9s} N={r['N']:3d} {r['variant']:8s} {r['model']} "
                  f"N_hat {r['N_hat']:3d} [{r['lo95']:.0f}, {r['hi95']:.0f}] rho {r['rho']:.3f} lam {r['lam']:.2f}", flush=True)
    return pd.DataFrame(out), profs


def main():
    RES.mkdir(exist_ok=True)
    jobs = [(a, sp, N, v, m, None) for a, sp, N in rows("dev") for v in VARIANTS for m in nmix.MODELS]
    r, profs = fit_all(jobs)
    r.sort_values(["species", "aviary", "variant", "model"]).to_csv(RES / "calls_to_callers.csv", index=False)
    np.savez_compressed(RES / "profiles_dev.npz", **profs)
    r["abs_err"] = (r.N_hat - r.N).abs()
    r["covered"] = (r.lo95 <= r.N) & (r.N <= r.hi95)
    print(r.pivot_table(index=["variant", "model"], columns="species", values="abs_err").round(1))


if __name__ == "__main__":
    main()

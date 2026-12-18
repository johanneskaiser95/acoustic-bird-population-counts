#!/usr/bin/env python3
"""Where does the N-mixture model identify N? v3 synthetic aviaries with known N (WP-C4-04).

The v3 generator (new_approach/synthetic/generator_v2.py) *is* a zero-inflated
beta-binomial: active with site probability a, then c ~ Beta(q k, (1-q) k) with k
log-uniform in 2..50 per day, then n_calls ~ Binomial(N, c), capped at n_max
(100 chorus/flock, 10 sparse). Calls = callers by construction. So two inputs
per aviary separate the model's own identifiability from the counter's error:
  truth   labels.csv n_calls (the model is almost exactly right: only kappa per day
          and the cap deviate)
  crnn    round(median over the 3 seeds of the v3 CRNN count), the realistic input
All synthetic clips lie between 06:00 and 06:50, one hour group, so M2 = M1
there and is not refitted; M3 = M1 + constant zero-inflation. On the crnn input M1 is
also fitted with the poisson observation stage (WP-C4-05), which lifts the bound N >= max(y)
that over-counting clips otherwise impose.
Identifiable = interval closed, N_hat off the grid end, interval within +-50 % of N_hat.

    ./synthetic.py            -> results/synthetic.csv, results/synthetic_summary.csv, results/fig_synthetic.png
    ./synthetic.py --summary  tables and figure from the existing synthetic.csv
"""
from __future__ import annotations
import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nmix
from dispersion import thin_step
from series import HERE, ROOT

RES = HERE / "results"
SPLITS = ("dev", "eval", "test")
MODELS = ("M0", "M1", "M3")


def aviary_series(split: str, av: str, lab: pd.DataFrame) -> pd.DataFrame | None:
    sp = av.rsplit("_N", 1)[0]
    base = ROOT / f"data/synthetic_{split}/crnn_v3"
    fs = [base / f"{sp}_seed{k}" / f"clips_{av}.csv" for k in (0, 1, 2)]
    if not all(f.exists() for f in fs):
        return None
    med = pd.concat([pd.read_csv(f) for f in fs]).groupby("file")["count"].median()   # names carry the day
    return lab.assign(crnn=lab.file.map(med))


def run(job):
    split, av, lab = job
    d = aviary_series(split, av, lab)
    if d is None or d.crnn.isna().any():
        return [dict(split=split, aviary=av, error="crnn missing")]
    out = []
    for inp, y in (("truth", d.n_calls.values.astype(int)), ("crnn", np.rint(d.crnn.values).astype(int))):
        L = thin_step(y)
        c = nmix.counts(y, w=1.0 / L)
        for m, caller in [(m, "plain") for m in MODELS] + ([("M1", "poisson")] if inp == "crnn" else []):
            f = nmix.fit(c, m, caller)
            f.pop("profile")
            out.append(dict(split=split, aviary=av, species=av.rsplit("_N", 1)[0], N=int(lab.population.iloc[0]),
                            input=inp, L=L, mean_y=float(y.mean()), vmr=float(y.var() / max(y.mean(), 1e-9)),
                            capped=int(lab.capped.sum()), **f))
    return out


def summarise(r: pd.DataFrame) -> pd.DataFrame:
    """Per input x model x species: share identifiable, share identifiable AND within +-25 %, coverage,
    and the N values where both hold -- the identifiable range asked for in WP-C4-04."""
    r = r.assign(rel_err=(r.N_hat - r.N) / r.N, covered=(r.lo95 <= r.N) & (r.N <= r.hi95),
                 tag=r.input + "/" + r.model + np.where(r.caller == "poisson", "+poisson", ""))
    r["good"] = r.identifiable & (r.rel_err.abs() <= 0.25)
    out = []
    for (tag, sp), g in r.groupby(["tag", "species"]):
        out.append(dict(tag=tag, species=sp, n=len(g), identifiable=g.identifiable.mean(), ident_and_within25=g.good.mean(),
                        coverage=g.covered.mean(), med_abs_rel_err=g.rel_err.abs().median(),
                        N_hat_is_max_y=(g.N_hat == g.ymax).mean(),
                        N_good=",".join(map(str, sorted(g[g.good].N.unique()))), N_all=",".join(map(str, sorted(g.N.unique())))))
    return pd.DataFrame(out)


def figure(r: pd.DataFrame):
    tags = [("truth", "M1", "plain"), ("truth", "M3", "plain"), ("crnn", "M1", "plain"), ("crnn", "M1", "poisson"), ("crnn", "M3", "plain")]
    sps = sorted(r.species.unique())
    fig, ax = plt.subplots(1, len(tags), figsize=(4 * len(tags), 4), sharey=True)
    for a, (inp, m, cal) in zip(ax, tags):
        g = r[(r.input == inp) & (r.model == m) & (r.caller == cal)]
        for sp in sps:
            x = g[g.species == sp].sort_values("N")
            a.plot(x.N, (x.N_hat.clip(upper=5 * x.N)) / x.N, marker=".", lw=.8, label=sp)
        a.axhline(1, c="k", lw=.5); a.axhspan(0.75, 1.25, color="grey", alpha=.15)
        a.set(xscale="log", yscale="log", title=f"{inp} {m}{'+poisson' if cal == 'poisson' else ''}", xlabel="true N")
    ax[0].set_ylabel("N_hat / N (clipped at 5)"); ax[-1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(RES / "fig_synthetic.png", dpi=110)


def main(refit: bool = True):
    RES.mkdir(exist_ok=True)
    if refit:
        jobs = []
        for split in SPLITS:
            lab = pd.read_csv(ROOT / f"data/synthetic_{split}/aviaries_v3/labels.csv")
            jobs += [(split, av, g) for av, g in lab.groupby("aviary_id", sort=False)]
        rows = []
        with ProcessPoolExecutor(min(12, os.cpu_count())) as ex:
            for res in ex.map(run, jobs):
                rows += res
                r = res[0]
                if "error" in r:
                    print(f"{r['split']:5s} {r['aviary']:22s} {r['error']}", flush=True); continue
                print(f"{r['split']:5s} {r['aviary']:22s} " + "  ".join(
                    f"{x['input'][:2]}/{x['model']}{'p' if x['caller'] == 'poisson' else ''} {x['N_hat']:3d} "
                    f"[{x['lo95']:.0f},{x['hi95']:.0f}]" for x in res), flush=True)
        pd.DataFrame(rows).to_csv(RES / "synthetic.csv", index=False)
    r = pd.read_csv(RES / "synthetic.csv")
    s = summarise(r)
    s.to_csv(RES / "synthetic_summary.csv", index=False)
    figure(r)
    with pd.option_context("display.width", 250, "display.max_colwidth", 70):
        print(s.round(2).to_string(index=False))


if __name__ == "__main__":
    import sys
    main(refit="--summary" not in sys.argv)

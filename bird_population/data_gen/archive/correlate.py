#!/usr/bin/env python3
"""Which generator metric predicts the downstream counter? (the WING paper's second question: MCD did not predict the
word error rate, a posteriorgram distance did)

One point = version x species x test source, with the purely synthetic counter's test MAE (downstream.py, mean over
seeds) as the target. Metrics: spec_l1 (MCD role), post_js (PPG-D role), fd, diversity (metrics.py), ARIA detection
rate and mean confidence on aviary background (detect.py). 'real' is left out: it is the reference the distances are
measured against, so it would sit at 0 on every distance by construction.

    $PY correlate.py      -> results/correlation.csv, results/correlation_points.csv, results/correlation_picks.csv
"""
from __future__ import annotations
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import config as C

METRICS = ["spec_l1", "post_js", "fd", "diversity", "det_rate", "mean_conf"]
N_PERM = 10_000


def points() -> pd.DataFrame:
    m = pd.read_csv(C.RESULTS / "metrics.csv")
    d = pd.read_csv(C.RESULTS / "detector.csv").query("cond == 'aviary'")[["version", "species", "source", "det_rate", "mean_conf"]]
    ds = pd.read_csv(C.RESULTS / "downstream.csv")
    ds = ds[~ds.source.str.contains(r"\+")]
    rows = []
    for so in ("xc", "inat"):
        t = ds[["species", "source", f"mae_{so}", f"ratio_{so}"]].rename(columns={"source": "version", f"mae_{so}": "mae", f"ratio_{so}": "ratio"})
        rows.append(t.assign(source=so))
    t = pd.concat(rows).dropna(subset=["mae"])
    p = t.merge(m, on=["version", "species", "source"]).merge(d, on=["version", "species", "source"])
    real = p[p.version == "real"].set_index(["species", "source"]).mae
    p["mae_vs_real"] = p.mae - p.set_index(["species", "source"]).index.map(real).to_numpy()
    return p[p.version != "real"]


def perm_p(x, y, rng) -> float:
    r = abs(spearmanr(x, y).statistic)
    null = np.array([abs(spearmanr(x, rng.permutation(y)).statistic) for _ in range(N_PERM)])
    return float((1 + (null >= r).sum()) / (1 + N_PERM))


def main() -> None:
    p = points()
    p.to_csv(C.RESULTS / "correlation_points.csv", index=False)
    rng, rows = np.random.default_rng(0), []
    # the target relative to the real-trained counter of the same species/source removes the species' difficulty,
    # which otherwise dominates a pooled correlation
    groups = [("all", p)] + [(sp, g) for sp, g in p.groupby("species")]
    for name, g in groups:
        for met in METRICS:
            ok = g[[met, "mae_vs_real"]].dropna()
            if len(ok) < 4 or ok[met].nunique() < 2:
                continue
            rows.append(dict(group=name, metric=met, n=len(ok), rho=spearmanr(ok[met], ok.mae_vs_real).statistic,
                             p_perm=perm_p(ok[met].to_numpy(), ok.mae_vs_real.to_numpy(), rng)))
    r = pd.DataFrame(rows).round(4)
    r.to_csv(C.RESULTS / "correlation.csv", index=False)
    print(r.to_string(index=False))
    # model selection among the generators only: copy_gl is real audio through the vocoder and wins any distance trivially
    picks = []
    for label, q in (("with copy_gl", p), ("generators only", p[p.version != "copy_gl"])):
        best = q.loc[q.groupby(["species", "source"]).mae.idxmin(), ["species", "source", "version", "mae"]]
        print(f"\nbest purely synthetic version per species/source ({label}):\n" + best.to_string(index=False))
        for met in METRICS:
            asc = met not in ("diversity", "det_rate", "mean_conf")
            pick = q.sort_values(met, ascending=asc).groupby(["species", "source"]).head(1)[["species", "source", "version"]]
            m = pick.merge(best, on=["species", "source"], suffixes=("", "_best"))
            picks.append(dict(candidates=label, metric=met, hit_rate=(m.version == m.version_best).mean(),
                              picked=" ".join(m.version), best=" ".join(m.version_best)))
            print(f"  {met:10s} picks the best version in {picks[-1]['hit_rate']:.0%} of species/source cells")
    pd.DataFrame(picks).round(3).to_csv(C.RESULTS / "correlation_picks.csv", index=False)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""WP-502: the population is constant within an aviary, so every day is a repeated measurement.
Paired Wilcoxon |error custom_1| vs |error reference| over the dev aviary-days (eval days all
have < 20 isolated calls, WP-204). Reference = new_approach `crnn top1pct` per day, median over
its three CRNN seeds, rate leave-one-aviary-out from the other dev aviary (the aviary-level
value is the mean over days, as in select.py).

    ./day_test.py [--method agglomerative]   reads results/hadada/counts_day.csv -> results/hadada/wilcoxon_day.txt
"""
from __future__ import annotations
import argparse, importlib.util
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import config as C

LABEL = "explorativ (Tor 1 grenzwertig)"


def reference_days() -> pd.DataFrame:
    spec = importlib.util.spec_from_file_location("na_select", C.HERE.parents[1] / "new_approach/select.py")
    S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)             # 'select' is a stdlib name
    sp = "Hadada ibis"
    dev = S.DEV[sp]
    per = []
    for d in S.CLIPDIR[sp]:
        for a in dev:
            df = pd.read_csv(d / f"clips_{a}.csv"); df["day"] = df.file.str.extract(S.PAT)[0]
            per += [(a, dd, S.CLIP["top1pct"](g["count"].values)) for dd, g in df.groupby("day")]
    x = pd.DataFrame(per, columns=["aviary", "day", "v"]).groupby(["aviary", "day"]).v.median().reset_index()
    avg = x.groupby("aviary").v.mean()
    rate = {a: float(np.mean([avg[o] / dev[o] for o in dev if o != a])) for a in dev}
    x["ref"] = [max(int(round(v / rate[a])), 0) for a, v in zip(x.aviary, x.v)]
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="agglomerative", help="custom_1 method (pre-registered: WP-505)")
    a = ap.parse_args()
    out = C.RESULTS / "hadada"
    t = pd.read_csv(out / "counts_day.csv")
    excl = t[t.method == "excluded"]
    t = t[t.method == a.method].merge(reference_days(), on=["aviary", "day"])
    e1, e2 = (t.estimate - t.truth).abs(), (t.ref - t.truth).abs()
    d = e1 - e2
    lines = [f"WP-502 · Hadada dev, Tag-Ebene · {LABEL}",
             f"custom_1 method: {a.method} · reference: new_approach crnn top1pct per day (LOO rate)",
             f"days used: {len(t)} · excluded (< 20 calls): {len(excl)} dev; eval: all 14 days < 20 calls (yield.csv, 0-13)", "",
             t[["aviary", "day", "truth", "n_calls", "estimate", "ref"]].to_string(index=False), "",
             f"MAE custom_1 {e1.mean():.3f} · MAE reference {e2.mean():.3f} · mean paired diff {d.mean():+.3f}",
             f"better / worse / tie (custom_1 vs reference): {(d < 0).sum()} / {(d > 0).sum()} / {(d == 0).sum()}"]
    if (d != 0).any():
        w = wilcoxon(e1, e2, zero_method="wilcox")
        nz = d[d != 0]
        rk = nz.abs().rank()
        rb = (rk[nz > 0].sum() - rk[nz < 0].sum()) / rk.sum()                          # matched-pairs rank-biserial
        lines += [f"Wilcoxon signed-rank (two-sided, zeros dropped, n = {len(nz)}): W = {w.statistic:.1f}, p = {w.pvalue:.4f}",
                  f"effect size: rank-biserial {rb:+.3f} (+1 = custom_1 always worse), median paired diff {d.median():+.2f}"]
    (out / "wilcoxon_day.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

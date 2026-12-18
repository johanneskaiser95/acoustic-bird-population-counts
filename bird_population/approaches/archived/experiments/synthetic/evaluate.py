#!/usr/bin/env python3
"""Three systems, calibrated on the dev aviaries only, scored on eval and test.

    ./evaluate.py                       -> results/<split>.csv, results/summary.json

baseline   the official recipe family: one-parameter rate on one stage-2 feature
           (CWR, bout rate, fCWR, adaptive-band contrast); the feature is picked by
           dev-LOO exactly as estimator.py does
rank1      Yang's stage 2: Ĉ = w1·μ + w2·σ + b, OLS on the dev aviaries, seed median
r1_r2      the rule of new_approach/select.py verbatim: best dev-LOO over every
           candidate below (baseline features, Yang's OLS, 18 CRNN statistics),
           ties broken by the spread of the per-bird rate across dev aviaries
new        pre-registered per regime: chorus/flock -> p99 of the per-clip counts per
           aviary; sparse -> mean of the top 1 % per day, averaged over days; then a
           one-parameter rate fitted on dev. 'new_devsel' additionally lets dev-LOO
           choose among the 18 clip-statistic × day-aggregation candidates (the
           approach of new_approach/select.py) — reported to show what selection costs.

Error is reported as MAE and as median relative error, because populations span
two orders of magnitude within a species.
"""
from __future__ import annotations
import json, re
from pathlib import Path

import numpy as np, pandas as pd
from scipy.stats import wilcoxon

from config import DATA, SFX, SPECIES, TAG, sub

RESULTS = Path(__file__).resolve().parent / f"results{SFX}{TAG}"

HERE = Path(__file__).resolve().parent
PAT = re.compile(r"rec_(d\d+)_")
BASEFEATS = ["confidence_weighted_rate", "bout_rate_per_hour", "flock_corrected_cwr", "adaptive_band_power_frac_contrast"]
CLIP = {"mean": lambda d: float(np.mean(d)), "p90": lambda d: float(np.percentile(d, 90)),
        "p99": lambda d: float(np.percentile(d, 99)),
        "top10pct": lambda d: float(np.sort(d)[-max(1, len(d) // 10):].mean()),
        "top5pct": lambda d: float(np.sort(d)[-max(1, len(d) // 20):].mean()),
        "top1pct": lambda d: float(np.sort(d)[-max(1, len(d) // 100):].mean())}
DAYAGG = {"aviary": None, "median": np.median, "mean": np.mean}
PREREG = {"chorus": ("p99", "aviary"), "flock": ("p99", "aviary"), "sparse": ("top1pct", "mean")}


def truth(split):
    gt = pd.read_csv(sub(split, "aviaries") / "ground_truth.csv")
    return {r.aviary_id: int(r["count"]) for _, r in gt.iterrows()}


def features(split):
    f = sub(split, "baseline") / "features.csv"
    return pd.read_csv(f).set_index("aviary") if f.exists() else None


def clip_stat(split, name, aviaries, cf, dayf, seeds=(0, 1, 2)):
    per = []
    for s in seeds:
        d = sub(split, "crnn") / f"{name}_seed{s}{TAG if split != 'dev' else ''}"
        if not all((d / f"clips_{a}.csv").exists() for a in aviaries):
            continue
        v = {}
        for a in aviaries:
            df = pd.read_csv(d / f"clips_{a}.csv")
            if dayf is None:
                v[a] = cf(df["count"].values)
            else:
                df["day"] = df.file.str.extract(PAT)[0]
                v[a] = float(dayf(df.groupby("day")["count"].apply(lambda x: cf(x.values)).values))
        per.append(v)
    return {a: float(np.median([p[a] for p in per])) for a in aviaries} if per else None


def rate_loo(vals, gt):
    """One-parameter rate: dev-LOO MAE and the full-dev rate."""
    avs = list(gt); errs = []
    rates = {a: vals[a] / gt[a] for a in avs if gt[a] > 0 and np.isfinite(vals[a])}
    if len(rates) < 2:
        return np.inf, np.nan
    for h in avs:
        r = np.mean([rates[a] for a in rates if a != h])
        errs.append(abs(round(vals[h] / r) - gt[h]))
    return float(np.mean(errs)), float(np.mean(list(rates.values())))


def evaluate() -> None:
    RESULTS.mkdir(exist_ok=True)
    gt = {s: truth(s) for s in DATA if (sub(s, "aviaries") / "ground_truth.csv").exists()}
    feats = {s: features(s) for s in gt}
    rows, chosen = [], {}
    for name, cfg in SPECIES.items():
        dev = {a: n for a, n in gt["dev"].items() if a.startswith(name + "_N")}
        if not dev:
            continue
        systems = {}   # system -> (dev_loo, predictor(split, aviary) -> int)
        allc = []      # (dev_loo, rate spread, name, predictor): the pool new_approach/select.py chooses from
        # --- baseline family, feature chosen by dev-LOO
        if feats.get("dev") is not None:
            best = None
            for fe in BASEFEATS:
                if fe not in feats["dev"].columns:
                    continue
                v = {a: float(feats["dev"].loc[a, fe]) for a in dev if a in feats["dev"].index}
                if len(v) < len(dev):
                    continue
                loo, rate = rate_loo(v, dev)
                if best is None or loo < best[0]:
                    best = (loo, rate, fe)
            if best:
                loo, rate, fe = best
                systems["baseline"] = (loo, lambda s, a, fe=fe, rate=rate: max(int(round(feats[s].loc[a, fe] / rate)), 0)
                                       if feats.get(s) is not None and a in feats[s].index else None)
                chosen[f"{name}/baseline"] = fe
                for fe2 in BASEFEATS:
                    if fe2 in feats["dev"].columns and all(a in feats["dev"].index for a in dev):
                        v = {a: float(feats["dev"].loc[a, fe2]) for a in dev}
                        loo2, rate2 = rate_loo(v, dev)
                        rv = [v[a] / dev[a] for a in dev if v[a] > 0]
                        allc.append((loo2, max(rv) / max(min(rv), 1e-12) if rv else np.inf, f"baseline {fe2}",
                                     lambda s, a, fe=fe2, rate=rate2: max(int(round(feats[s].loc[a, fe] / rate)), 0)
                                     if feats.get(s) is not None and a in feats[s].index else None))
        # --- rank 1: OLS on (μ, σ)
        st = {s: {} for s in gt}
        ok = True
        for s in gt:
            avs = [a for a in gt[s] if a.startswith(name + "_N")]
            mu = clip_stat(s, name, avs, CLIP["mean"], None); sd = clip_stat(s, name, avs, lambda d: float(np.std(d)), None)
            if mu is None or sd is None:
                ok = False; break
            st[s] = {a: (mu[a], sd[a]) for a in avs}
        if ok:
            X = np.array([[*st["dev"][a], 1.0] for a in dev]); y = np.array(list(dev.values()), float)
            w = np.linalg.lstsq(X, y, rcond=None)[0]; errs = []
            for i, a in enumerate(dev):
                m = np.ones(len(dev), bool); m[i] = False
                wi = np.linalg.lstsq(X[m], y[m], rcond=None)[0]; errs.append(abs(round(X[i] @ wi) - y[i]))
            systems["rank1"] = (float(np.mean(errs)), lambda s, a, w=w, st=st: max(int(round(np.array([*st[s][a], 1.0]) @ w)), 0))
            allc.append((float(np.mean(errs)), np.inf, "yang_ols", systems["rank1"][1]))
            # --- new approach, pre-registered
            cn, dn = PREREG[cfg["regime"]]
            vals = {s: clip_stat(s, name, [a for a in gt[s] if a.startswith(name + "_N")], CLIP[cn], DAYAGG[dn]) for s in gt}
            loo, rate = rate_loo(vals["dev"], dev)
            systems["new"] = (loo, lambda s, a, vals=vals, rate=rate: max(int(round(vals[s][a] / rate)), 0))
            chosen[f"{name}/new"] = f"{cn}+{dn}"
            # --- new approach, dev-selected among 18
            cands = []
            for cn2, cf in CLIP.items():
                for dn2, dayf in DAYAGG.items():
                    v2 = {s: clip_stat(s, name, [a for a in gt[s] if a.startswith(name + "_N")], cf, dayf) for s in gt}
                    loo2, rate2 = rate_loo(v2["dev"], dev)
                    rv = [v2["dev"][a] / dev[a] for a in dev]
                    cands.append((loo2, max(rv) / max(min(rv), 1e-12), f"{cn2}+{dn2}", v2, rate2))
                    allc.append((loo2, max(rv) / max(min(rv), 1e-12), f"crnn {cn2}+{dn2}",
                                 lambda s, a, v2=v2, rate2=rate2: max(int(round(v2[s][a] / rate2)), 0)))
            cands.sort(key=lambda c: (c[0], c[1])); c = cands[0]
            systems["new_devsel"] = (c[0], lambda s, a, v2=c[3], rate2=c[4]: max(int(round(v2[s][a] / rate2)), 0))
            chosen[f"{name}/new_devsel"] = c[2]
        if allc:   # the r1_r2 rule: best dev-LOO over *all* candidates, ties broken by rate spread
            allc.sort(key=lambda c: (c[0], c[1])); c = allc[0]
            systems["r1_r2"] = (c[0], c[3]); chosen[f"{name}/r1_r2"] = c[2]
        for s in gt:
            for a, n in gt[s].items():
                if not a.startswith(name + "_N"):
                    continue
                for sysname, (loo, pred) in systems.items():
                    p = pred(s, a)
                    if p is None:
                        continue
                    rows.append({"split": s, "species": name, "regime": cfg["regime"], "aviary": a, "true": n,
                                 "system": sysname, "pred": p, "abs_err": abs(p - n), "rel_err": abs(p - n) / n, "dev_loo": loo})
    df = pd.DataFrame(rows)
    if df.empty:
        print("nichts zu bewerten"); return
    for s, g in df.groupby("split"):
        g.to_csv(RESULTS / f"{s}.csv", index=False)
    summary = {"chosen": chosen, "splits": {}}
    for s, g in df.groupby("split"):
        print(f"\n=== {s} · {g.aviary.nunique()} virtuelle Volieren ===")
        tab = g.pivot_table(index=["regime", "species"], columns="system", values="abs_err", aggfunc="mean")
        rel = g.pivot_table(index=["regime", "species"], columns="system", values="rel_err", aggfunc="median")
        print("MAE:\n" + tab.round(2).to_string()); print("\nMedian rel. Fehler:\n" + rel.round(3).to_string())
        tot = g.groupby("system").agg(mae=("abs_err", "mean"), medrel=("rel_err", "median"))
        print("\ngesamt:\n" + tot.round(3).to_string())
        summary["splits"][s] = {"mae": tot.mae.to_dict(), "median_rel": tot.medrel.to_dict()}
        if s != "dev":
            p = g.pivot_table(index="aviary", columns="system", values="abs_err")
            for other in ("new", "r1_r2", "rank1"):
                if {"baseline", other} <= set(p.columns):
                    q = p[["baseline", other]].dropna(); d = q["baseline"] - q[other]
                    if (d != 0).sum() >= 5:
                        w = wilcoxon(q["baseline"], q[other])
                        summary["splits"][s][f"wilcoxon_baseline_vs_{other}"] = {"p": float(w.pvalue), "n": int(len(d)), "better": int((d > 0).sum()), "worse": int((d < 0).sum())}
                        print(f"Wilcoxon baseline vs {other:6s}: p = {w.pvalue:.2e} · besser {int((d>0).sum())}/{len(d)} · schlechter {int((d<0).sum())}")
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    evaluate()

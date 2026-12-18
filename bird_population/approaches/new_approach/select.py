#!/usr/bin/env python3
"""Pick, per species, the best of every approach this project has built -- on
the development set alone -- and score the winner on the six evaluation rows.

Candidates per species:
  baseline      the official detection-rate recipe for that species
  leon          that recipe multiplied by estoc_banda in the species' own band
  yang_ols      Yang's stage 2 on the CRNN outputs: OLS over mu and sigma
  crnn_<stat>   the CRNN outputs through a one-parameter rate, with the count
                read off a tail statistic per aviary-day

Selection: leave-one-aviary-out MAE on dev, ties broken by the spread of the
per-aviary rate. Evaluation rows are scored once, afterwards, never consulted.

    ./select.py
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
APPR = HERE.parent
BASE = APPR / "baseline"
MODELS = HERE / "models"          # copies of the nine CRNN checkpoints and their per-clip outputs
PAT = re.compile(r"rec_(d\d+)_")

DEV = {"Greater flamingo": {"dev_aviary_2": 107, "dev_aviary_4": 161, "dev_aviary_5": 52, "dev_aviary_6": 52},
       "Red-billed quelea": {"dev_aviary_1": 153, "dev_aviary_3": 61},
       "Hadada ibis": {"dev_aviary_2": 6, "dev_aviary_4": 4}}
EVAL = {"Greater flamingo": {"eval_aviary_4": 11, "eval_aviary_8": 195},
        "Red-billed quelea": {"eval_aviary_1": 153, "eval_aviary_2": 61},
        "Hadada ibis": {"eval_aviary_6": 4, "eval_aviary_7": 4}}
BASEFEAT = {"Greater flamingo": "flock_corrected_cwr",
            "Red-billed quelea": "confidence_weighted_rate",
            "Hadada ibis": "bout_rate_per_hour"}
CLIPDIR = {"Greater flamingo": [MODELS / f"flamingo_seed{s}" for s in (0, 1, 2)],
           "Red-billed quelea": [MODELS / f"quelea_seed{s}" for s in (0, 1, 2)],
           "Hadada ibis": [MODELS / f"ibis_seed{s}" for s in (0, 1, 2)]}
ESTOC_KEY = {"Greater flamingo": "flamingo", "Red-billed quelea": "quelea", "Hadada ibis": "ibis"}

CLIP = {"mean": lambda d: float(d.mean()),
        "p90": lambda d: float(np.percentile(d, 90)),
        "p99": lambda d: float(np.percentile(d, 99)),
        "top10pct": lambda d: float(np.sort(d)[-max(1, len(d) // 10):].mean()),
        "top5pct": lambda d: float(np.sort(d)[-max(1, len(d) // 20):].mean()),
        "top1pct": lambda d: float(np.sort(d)[-max(1, len(d) // 100):].mean())}
DAYAGG = {"aviary": None, "median": np.median, "mean": np.mean}

feats = pd.concat([pd.read_csv(BASE / "features/stage2_features_aria.csv"),
                   pd.read_csv(BASE / "features/stage2_features_eval.csv")])


def rate_scores(vals: dict, dev: dict, ev: dict):
    """One-parameter rate: LOO over dev aviaries, then eval with all of dev."""
    rates = {a: vals[a] / dev[a] for a in dev}
    errs = []
    for held in dev:
        r = float(np.mean([rates[a] for a in dev if a != held]))
        errs.append(abs(max(round(vals[held] / r), 0) - dev[held]))
    r_all = float(np.mean(list(rates.values())))
    preds = {a: max(int(round(vals[a] / r_all)), 0) for a in ev}
    rv = list(rates.values())
    return (float(np.mean(errs)), float(max(rv) / max(min(rv), 1e-12)),
            preds, float(np.mean([abs(preds[a] - ev[a]) for a in ev])))


def clip_vals(dirs, aviaries, cf, dayf):
    """Median across seeds of the per-aviary statistic."""
    per = []
    for d in dirs:
        if not all((d / f"clips_{a}.csv").exists() for a in aviaries):
            return None
        v = {}
        for a in aviaries:
            df = pd.read_csv(d / f"clips_{a}.csv")
            if dayf is None:
                v[a] = cf(df["count"].values)
            else:
                df["day"] = df.file.str.extract(PAT)[0]
                v[a] = float(dayf(df.groupby("day")["count"].apply(lambda x: cf(x.values)).values))
        per.append(v)
    return {a: float(np.median([p[a] for p in per])) for a in aviaries}


def candidates(sp: str) -> list[dict]:
    dev, ev = DEV[sp], EVAL[sp]
    avs = list(dev) + list(ev)
    f = feats[feats.species == sp].set_index("aviary")[BASEFEAT[sp]].to_dict()
    out = []
    d, s, p, e = rate_scores(f, dev, ev)
    out.append({"name": f"baseline ({BASEFEAT[sp]})", "dev": d, "spread": s, "pred": p, "eval": e})
    mp = HERE / "estoc" / ESTOC_KEY[sp] / "means.json"
    if mp.exists():
        m = json.loads(mp.read_text())
        if all(a in m for a in avs):
            x = {a: f[a] * m[a] for a in avs}
            d, s, p, e = rate_scores(x, dev, ev)
            out.append({"name": "leon (× estoc_banda)", "dev": d, "spread": s, "pred": p, "eval": e})
    dirs = CLIPDIR[sp]
    if sp == "Greater flamingo" and all((dirs[0] / f"clips_{a}.csv").exists() for a in avs):
        per = []
        errs = []
        for dd in dirs:
            st = {a: (lambda c: (float(c.mean()), float(c.std())))(pd.read_csv(dd / f"clips_{a}.csv")["count"]) for a in avs}
            X = np.array([[*st[a], 1.0] for a in dev]); y = np.array(list(dev.values()), float)
            w = np.linalg.lstsq(X, y, rcond=None)[0]
            for i, a in enumerate(dev):
                mm = np.ones(len(dev), bool); mm[i] = False
                wi = np.linalg.lstsq(X[mm], y[mm], rcond=None)[0]
                errs.append(abs(round(X[i] @ wi) - y[i]))
            per.append({a: max(int(round(np.array([*st[a], 1.0]) @ w)), 0) for a in ev})
        p = {a: int(np.median([q[a] for q in per])) for a in ev}
        out.append({"name": "yang_ols (μ, σ)", "dev": float(np.mean(errs)), "spread": np.inf,
                    "pred": p, "eval": float(np.mean([abs(p[a] - ev[a]) for a in ev]))})
    for cn, cf in CLIP.items():
        for dn, dayf in DAYAGG.items():
            v = clip_vals(dirs, avs, cf, dayf)
            if v is None:
                continue
            d, s, p, e = rate_scores(v, dev, ev)
            out.append({"name": f"crnn {cn} + {dn}", "dev": d, "spread": s, "pred": p, "eval": e})
    return out


def main() -> None:
    chosen, rows = {}, []
    for sp in DEV:
        cs = sorted(candidates(sp), key=lambda c: (c["dev"], c["spread"]))
        print(f"\n=== {sp} · {len(cs)} Kandidaten, Auswahl nach dev-LOO ===")
        print(f"{'Kandidat':26s} {'dev-LOO':>9s} {'Spreiz.':>8s} | {'Eval-MAE':>9s}  Vorhersage")
        for c in cs[:6]:
            mark = " ←" if c is cs[0] else ""
            print(f"{c['name']:26s} {c['dev']:9.2f} {c['spread']:8.2f} | {c['eval']:9.2f}  "
                  f"{'/'.join(str(v) for v in c['pred'].values())}{mark}")
        best = cs[0]; chosen[sp] = best
        for a, v in best["pred"].items():
            rows.append({"aviary_id": a, "species": sp, "true": EVAL[sp][a], "pred": v,
                         "method": best["name"]})
    m = pd.DataFrame(rows); m["abs_err"] = (m.pred - m.true).abs()
    print("\n" + "=" * 78)
    print(f"{'Voliere':16s} {'Art':20s} {'wahr':>5s} {'Vorh.':>6s} {'Fehler':>7s}  Methode")
    for _, r in m.sort_values(["species", "aviary_id"]).iterrows():
        print(f"{r.aviary_id:16s} {r.species:20s} {r.true:5d} {r.pred:6d} {r.pred-r.true:+7d}  {r.method}")
    print()
    for sp, g in m.groupby("species"):
        print(f"  MAE {sp:20s} {g.abs_err.mean():7.2f}   (dev-LOO {chosen[sp]['dev']:.2f})")
    print(f"  MAE {'alle 6 Zeilen':20s} {m.abs_err.mean():7.2f}")
    print(f"\n  Vergleich · offizielle Baseline 24,50 · Rang 3 22,67 · Rang 2 13,33 · Rang 1 9,17")
    m.to_csv(HERE / "predictions.csv", index=False)
    (HERE / "summary.json").write_text(json.dumps(
        {"mae_total": float(m.abs_err.mean()),
         "mae_species": {s: float(g.abs_err.mean()) for s, g in m.groupby("species")},
         "chosen": {s: {k: v for k, v in c.items() if k != "pred"} | {"pred": c["pred"]}
                    for s, c in chosen.items()},
         "rows": rows}, indent=2, default=float))


if __name__ == "__main__":
    main()

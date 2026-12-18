#!/usr/bin/env python3
"""The combined system: rank 1 for the flamingo, rank 2 for the other two.

  Greater flamingo    Yang's Mel-CRNN (../../r1_yang_crnn, v2 snippets, 3 seeds
                      ensembled by median) -> mu, sigma -> OLS on the four dev
                      aviaries, exactly his stage 2.
  Red-billed quelea   Leon's feature in the measured quelea band:
  Hadada ibis         fCWR x estoc_banda -> N = feature / r, r from the dev
                      aviaries. One parameter, not his two: with two dev
                      aviaries a line through two points has no residual and no
                      leave-one-out.

Scored on all six main-target evaluation rows -- the challenge metric.

    ./combine.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

HERE = Path(__file__).resolve().parent
APPR = HERE.parent
ROOT = HERE.parents[1]
BASE = APPR / "baseline"
MODELS = HERE / "models"
sys.path.insert(0, str(HERE))

DEV_FLAM = {"dev_aviary_2": 107, "dev_aviary_4": 161, "dev_aviary_5": 52, "dev_aviary_6": 52}
EVAL_FLAM = {"eval_aviary_4": 11, "eval_aviary_8": 195}
DEV = {"Red-billed quelea": {"dev_aviary_1": 153, "dev_aviary_3": 61},
       "Hadada ibis": {"dev_aviary_2": 6, "dev_aviary_4": 4}}
EVAL = {"Red-billed quelea": {"eval_aviary_1": 153, "eval_aviary_2": 61},
        "Hadada ibis": {"eval_aviary_6": 4, "eval_aviary_7": 4}}
SEEDS = (0, 1, 2)


def flamingo() -> tuple[dict, dict]:
    """Median over the three v2 seeds of Yang's own stage 2."""
    preds, loo_errs = {}, []
    per_seed = {}
    for s in SEEDS:
        d = MODELS / f"flamingo_seed{s}"
        stats = {}
        for av in list(DEV_FLAM) + list(EVAL_FLAM):
            f = d / f"clips_{av}.csv"
            if not f.exists():
                return {}, {}
            c = pd.read_csv(f)["count"]
            stats[av] = (float(c.mean()), float(c.std()))
        X = np.array([[*stats[a], 1.0] for a in DEV_FLAM]); y = np.array(list(DEV_FLAM.values()), float)
        w = np.linalg.lstsq(X, y, rcond=None)[0]
        for i, av in enumerate(DEV_FLAM):
            m = np.ones(len(DEV_FLAM), bool); m[i] = False
            wi = np.linalg.lstsq(X[m], y[m], rcond=None)[0]
            loo_errs.append(abs(round(X[i] @ wi) - y[i]))
        per_seed[s] = {a: max(int(round(np.array([*stats[a], 1.0]) @ w)), 0) for a in EVAL_FLAM}
    for a in EVAL_FLAM:
        preds[a] = int(np.median([per_seed[s][a] for s in SEEDS]))
    return preds, {"dev_loo_mae": float(np.mean(loo_errs)), "per_seed": per_seed}


def rank2(species: str) -> tuple[dict, dict]:
    key = {"Red-billed quelea": "quelea", "Hadada ibis": "ibis"}[species]
    means = json.loads((HERE / "estoc" / key / "means.json").read_text())
    feats = pd.concat([pd.read_csv(BASE / "features/stage2_features_aria.csv"),
                       pd.read_csv(BASE / "features/stage2_features_eval.csv")])
    f = feats[feats.species == species].set_index("aviary")["flock_corrected_cwr"].to_dict()
    x = {a: f[a] * means[a] for a in list(DEV[species]) + list(EVAL[species])}
    rates = {a: x[a] / DEV[species][a] for a in DEV[species]}
    r = float(np.mean(list(rates.values())))
    loo = []
    for held in DEV[species]:
        other = [a for a in DEV[species] if a != held][0]
        loo.append(abs(max(round(x[held] / rates[other]), 0) - DEV[species][held]))
    preds = {a: max(int(round(x[a] / r)), 0) for a in EVAL[species]}
    return preds, {"dev_loo_mae": float(np.mean(loo)), "r": r,
                   "feature": {a: round(v, 4) for a, v in x.items()},
                   "estoc": {a: round(means[a], 6) for a in x}}


def main() -> None:
    rows, info = [], {}
    fp, fi = flamingo()
    if fp:
        info["Greater flamingo"] = fi
        for a, p in fp.items():
            rows.append({"aviary_id": a, "species": "Greater flamingo",
                         "true": EVAL_FLAM[a], "pred": p, "quelle": "Rang 1 · CRNN"})
    for sp in DEV:
        p, i = rank2(sp); info[sp] = i
        for a, v in p.items():
            rows.append({"aviary_id": a, "species": sp, "true": EVAL[sp][a], "pred": v,
                         "quelle": "Rang 2 · fCWR × estoc"})
    m = pd.DataFrame(rows); m["abs_err"] = (m.pred - m.true).abs()
    m = m.sort_values(["species", "aviary_id"])
    print(f"{'Voliere':16s} {'Art':20s} {'wahr':>5s} {'Vorh.':>6s} {'Fehler':>7s}  Quelle")
    for _, r in m.iterrows():
        print(f"{r.aviary_id:16s} {r.species:20s} {r.true:5d} {r.pred:6d} {r.pred-r.true:+7d}  {r.quelle}")
    print()
    for sp, g in m.groupby("species"):
        print(f"  MAE {sp:20s} {g.abs_err.mean():6.2f}   (dev-LOO {info[sp]['dev_loo_mae']:.2f})")
    print(f"  MAE {'alle 6 Zeilen':20s} {m.abs_err.mean():6.2f}")
    m.to_csv(HERE / "predictions.csv", index=False)
    (HERE / "summary.json").write_text(json.dumps(
        {"mae_total": float(m.abs_err.mean()),
         "mae_species": {s: float(g.abs_err.mean()) for s, g in m.groupby("species")},
         "info": info, "rows": rows}, indent=2, default=float))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Eval run (WP-C7-06): the main variant and the other four curves on the six eval rows.

Nothing is chosen here. Shape theta = the synthetic fit (curves.choose() picked the
main curve before dev), gain s from all dev aviaries of the species (dev used LOO),
interval = uncertainty.interval() with every dev aviary as calibration, version
"calibrated" as on the dev rows. Refuses to run unless results/eval/preregistration.json
matches; the eval truth is never read (its column in the stage-2 table is dropped).

    ./evaltest.py   -> results/eval.csv, results/intervals_eval.csv, eval rows in predictions.csv
"""
from __future__ import annotations
import importlib.util, multiprocessing as mp, os
from concurrent.futures import ProcessPoolExecutor

import numpy as np, pandas as pd

import curves as C
from devtest import chosen, shapes, theta
from features import APPR, ARIA, HERE, REAL_CLIPS, RES, Aviary, real
from shape import cap
from uncertainty import Unit, interval, sigma, theta_pool

spec = importlib.util.spec_from_file_location("freeze", APPR / "archived/custom_1/freeze.py")
freeze = importlib.util.module_from_spec(spec); spec.loader.exec_module(freeze)

EVAL = {"Greater flamingo": ("eval_aviary_4", "eval_aviary_8"), "Hadada ibis": ("eval_aviary_6", "eval_aviary_7"),
        "Red-billed quelea": ("eval_aviary_1", "eval_aviary_2")}
EVAL_BASE = APPR / "baseline/features/stage2_features_eval.csv"
EVAL_DET = APPR / "baseline/detections_eval"


def eval_aviary(sp: str, name: str) -> Aviary:
    b = pd.read_csv(EVAL_BASE).drop(columns=["ground_truth_count"])
    b = b[(b.species == sp) & (b.aviary == name)].iloc[0].to_dict()
    dirs = [REAL_CLIPS / f"{C.SPECIES[sp]['key']}_seed{k}" for k in C.SEEDS]
    av = Aviary(name, 0, "real", "eval", sp, dirs, b, EVAL_DET / f"{name}_detections.csv", ARIA[sp])
    av.N = np.nan                                                        # unknown: interval() reports no coverage
    return av


def main():
    freeze.check(HERE, "eval", current=["*.py"], log=True)
    shapes()                                                             # cached before the fork
    rows, jobs = [], []
    for sp, cfg in C.SPECIES.items():
        feat, K, main_curve = cfg["main"], cap(cfg["donor"]), chosen(sp)
        devs = real(sp)
        fd, nd = np.array([a.value(feat) for a in devs]), np.array([a.N for a in devs], float)
        pool = theta_pool(sp)
        for name in EVAL[sp]:
            av = eval_aviary(sp, name)
            f = av.value(feat)
            for curve in C.CURVES:
                th = theta(sp, feat, curve)
                s, _ = C.fit_scale(curve, fd, nd, th, K)
                rows.append(dict(target=sp, aviary=name, feature=feat, curve=curve, main=curve == main_curve, f=f, theta=th,
                                 gain=s, n_cal=len(devs), pred=float(np.round(C.predict(curve, f, th, s, K)))))
            jobs.append((sp, Unit(av, feat), [Unit(a, feat) for a in devs], pool, sigma(sp, None), "eval aviary"))
    d = pd.DataFrame(rows)
    d.to_csv(RES / "eval.csv", index=False)
    with ProcessPoolExecutor(min(6, os.cpu_count()), mp_context=mp.get_context("fork")) as ex:
        iv = pd.DataFrame([r for rs in ex.map(interval, jobs) for r in rs]).rename(columns={"unit": "aviary"})
    iv.drop(columns=[c for c in iv if c.startswith(("cov", "relw")) or c == "N"]).to_csv(RES / "intervals_eval.csv", index=False)

    m = d[d.main].merge(iv[iv.version == "calibrated"][["target", "aviary", "point", "sigma", "lo80", "hi80", "lo95", "hi95"]],
                        on=["target", "aviary"])
    assert (m.pred == m.point).all(), m[["aviary", "pred", "point"]]
    out = []
    for r in d.itertuples():
        desc = f"{r.curve}" + ("" if r.curve == "lin0" else f"(theta={r.theta:.3g} synthetic {C.SPECIES[r.target]['donor']})") \
            + f" on {r.feature}, gain from all dev aviaries"
        q = m[(m.aviary == r.aviary) & (m.target == r.target)] if r.main else None
        for var in (["main"] if r.main else []) + [f"curve_{r.curve}"]:
            lo, hi, lo80, hi80 = q[["lo95", "hi95", "lo80", "hi80"]].iloc[0].round(1) if var == "main" else (np.nan,) * 4
            out.append(dict(aviary_id=r.aviary, species=r.target, split="eval", level="aviary", day=None, predicted_count=int(r.pred),
                            lo95=lo, hi95=hi, seed=None, variant=var, method=desc, lo80=lo80, hi80=hi80))
    old = pd.read_csv(HERE / "predictions.csv", dtype={"day": str, "variant": str})
    new = pd.concat([old[old.split != "eval"], pd.DataFrame(out)], ignore_index=True)[old.columns]
    new.to_csv(HERE / "predictions.csv", index=False)
    pd.set_option("display.width", 250)
    print(m[["target", "aviary", "curve", "f", "gain", "pred", "lo80", "hi80", "lo95", "hi95"]].round(2).to_string(index=False))
    print(f"{len(out)} eval rows -> predictions.csv")


if __name__ == "__main__":
    main()

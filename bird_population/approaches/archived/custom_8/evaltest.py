#!/usr/bin/env python3
"""Eval run (WP-C8-06): the fixed baseline model per species on every cleaned variant x protocol.

Rates come from all dev aviaries of the same variant x protocol (dev features,
legal = one list per split), applied to the eval features of that variant with
the baseline's own full-dev route (approaches/baseline/predict_eval.py). Main =
target_legal (fixed in WP-C8-06 before any eval feature existed); the oracle rows
use the post-challenge inventory and are reported separately, never as the result.
Refuses to run unless results/eval/preregistration.json matches; eval truth is not
read (feature_builder writes its count column, which is dropped here).

    ./clean.py features eval && ./evaltest.py   -> results/eval.csv, eval rows in predictions.csv
"""
from __future__ import annotations
import importlib.util
import numpy as np, pandas as pd

import common as C
from clean import PROTOCOLS, VARIANTS
from devtest import COLS, FEAT, FIXED

MAIN = "target_legal"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


freeze = load("freeze", C.ROOT / "approaches/archived/custom_1/freeze.py")
PE = load("baseline_predict_eval", C.BASE / "predict_eval.py")
DISPLAY = {"greater flamingo": "Greater flamingo", "red billed quelea": "Red-billed quelea", "hadada ibis": "Hadada ibis"}
RECIPE = {DISPLAY[k]: FEAT[m] for k, m in FIXED.items()}


def main():
    freeze.check(C.HERE, "eval", current=["*.py"], log=True)
    dv = pd.read_csv(C.RES / "dev.csv")
    rows, out = [], []
    for v in VARIANTS:
        for p in PROTOCOLS:
            dev = pd.read_csv(C.RES / f"features_{v}_{p}.csv")
            for a in dev.aviary.unique():                                    # same route as the dev LOO?
                r = PE.fit_rates(dev[dev.aviary != a], RECIPE)
                for x in PE.predict(dev[dev.aviary == a], r, RECIPE).itertuples():
                    ref = dv[(dv.variant == v) & (dv.protocol == p) & dv.fixed & (dv.aviary == a) & (dv.species == x.species)]
                    assert len(ref) == 1 and int(ref.pred.iloc[0]) == x.predicted_count, (v, p, a, x)
            ev = pd.read_csv(C.RES / f"features_{v}_{p}_eval.csv").drop(columns=["ground_truth_count"])
            rates = PE.fit_rates(dev, RECIPE)
            pr = PE.predict(ev, rates, RECIPE).assign(variant=v, protocol=p)
            rows.append(pr)
            out += [dict(aviary_id=x.aviary_id, species=x.species, split="eval", level="aviary", day=None,
                         predicted_count=int(x.predicted_count), lo95=None, hi95=None, seed=None, variant=f"{v}_{p}",
                         method=f"baseline {x.feature} on {v}/{p} detections, rate from all dev aviaries")
                    for x in pr.itertuples()]
    pd.concat(rows).to_csv(C.RES / "eval.csv", index=False)
    old = pd.read_csv(C.HERE / "predictions.csv", dtype={"day": str, "variant": str})
    pd.concat([old[old.split != "eval"], pd.DataFrame(out, columns=COLS)]).to_csv(C.HERE / "predictions.csv", index=False)
    e = pd.concat(rows)
    print(e.pivot_table(index=["aviary_id", "species"], columns=["variant", "protocol"], values="predicted_count").to_string())
    print(f"{len(out)} eval rows -> predictions.csv; main = {MAIN}")


if __name__ == "__main__":
    main()

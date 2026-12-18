#!/usr/bin/env python3
"""Stage 3 · estimator: one rate per individual, identical in every run (baseline predict_eval = new_approach select).

rate = mean over the calibration aviaries of feature / count; prediction = max(round(feature / rate), 0).
dev rows: leave-one-aviary-out (calibration = the other dev aviaries of the species) · eval rows: all dev aviaries.

    $PY s3_estimate.py <run>        -> runs/<run>/03_estimate/<species>.csv
"""
from __future__ import annotations
import argparse
import numpy as np, pandas as pd
import config as C


def estimate(f: pd.DataFrame) -> pd.DataFrame:
    dev = f[f.split == "dev"].set_index("aviary")
    rate = dev.feature / dev.true_count
    rows = []
    for r in f.itertuples():
        cal = rate.drop(r.aviary) if r.split == "dev" else rate
        k = float(cal.mean())
        pred = max(int(round(r.feature / k)), 0) if np.isfinite(r.feature) and k > 0 else np.nan
        rows.append(dict(aviary=r.aviary, split=r.split, feature=r.feature, rate=k, calibration=" ".join(cal.index),
                         predicted_count=pred, true_count=r.true_count))
    return pd.DataFrame(rows)


def build(run: str) -> None:
    out = C.RUNS / run / "03_estimate"
    out.mkdir(parents=True, exist_ok=True)
    for sp in C.SPECIES:
        estimate(pd.read_csv(C.RUNS / run / "02_aviary" / f"{sp}.csv")).to_csv(out / f"{sp}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    build(C.name(C.parse(ap.parse_args().run)))

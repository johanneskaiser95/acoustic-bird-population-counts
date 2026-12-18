#!/usr/bin/env python3
"""Stage 4 · score: absolute errors per row, MAE per species and split (dev = leave-one-out, eval = the six rows).

    $PY s4_score.py <run>           -> runs/<run>/predictions.csv, runs/<run>/metrics.json
"""
from __future__ import annotations
import argparse, json
import pandas as pd
import config as C


def build(run: str) -> dict:
    p = pd.concat([pd.read_csv(C.RUNS / run / "03_estimate" / f"{sp}.csv").assign(species=sp) for sp in C.SPECIES])
    p["abs_err"] = (p.predicted_count - p.true_count).abs()
    p[["species", "aviary", "split", "feature", "rate", "predicted_count", "true_count", "abs_err"]].to_csv(
        C.RUNS / run / "predictions.csv", index=False)
    m = {"run": run, "switches": list(C.parse(run)),
         **{f"{split}_mae_{sp}": float(g.abs_err.mean()) for (sp, split), g in p.groupby(["species", "split"])},
         "eval_mae": float(p[p.split == "eval"].abs_err.mean()), "dev_mae": float(p[p.split == "dev"].abs_err.mean())}
    (C.RUNS / run / "metrics.json").write_text(json.dumps(m, indent=1))
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    print(json.dumps(build(C.name(C.parse(ap.parse_args().run))), indent=1))

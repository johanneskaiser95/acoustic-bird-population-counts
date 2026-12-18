#!/usr/bin/env python3
"""WP-F-14: aviary MAE for the generators of seeds 1 and 2, and the WP-F-13 contrasts per generator seed.

    $PY score_seeds.py    -> results/seeds/runs.csv, contrasts.csv, replication.csv
"""
from __future__ import annotations
import hashlib, json
import pandas as pd

import seeds as SD
import run as RUN
import score as S

REC = RUN.HERE / "prereg_seeds.json"


def check() -> None:
    S.check()
    for f, h in json.loads(REC.read_text())["code"].items():
        if hashlib.sha256((RUN.HERE / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f"{f} changed after the freeze")


def finding(c: pd.DataFrame) -> str:
    """per contrast and species: 'a' or 'b' when dev and eval agree under the WP-F-13 rule, else 'none'"""
    if c.better.all():
        return "a"
    rev = (c.mean_b < c.mean_a) & (c.b_better > c.seeds / 2)
    return "b" if rev.all() else "none"


def main() -> None:
    check()
    f13 = json.loads((RUN.HERE / "prereg.json").read_text())["contrasts"]
    new = pd.DataFrame([r for g in SD.NEW for r in S.scored(g)])
    d = pd.concat([new, pd.read_csv(RUN.HERE / "results/runs.csv")], ignore_index=True)
    out = RUN.HERE / "results/seeds"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "runs.csv", index=False)
    c = pd.concat([S.contrasts(d, {"contrasts": {k: [x.replace("_s0_", f"_s{s}_") for x in ab] for k, ab in f13.items()}}).assign(gen_seed=s)
                   for s in (0, *SD.GEN_SEEDS)], ignore_index=True)
    c.round(3).to_csv(out / "contrasts.csv", index=False)
    f = c.groupby(["contrast", "species", "gen_seed"]).apply(finding).unstack("gen_seed")
    f["replicated"] = f.nunique(axis=1).eq(1) & f[0].ne("none")
    f.to_csv(out / "replication.csv")
    print(c.round(2).to_string(index=False), f.to_string(), sep="\n\n")


if __name__ == "__main__":
    main()

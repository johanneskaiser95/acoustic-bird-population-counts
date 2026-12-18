#!/usr/bin/env python3
"""WP-N-08: aviary MAE for multibudget_s{0,1,2}_g2 and the contrast guidance_budget of prereg_mbg2.json per generator seed.

    $PY score_mbg2.py    -> results/mbg2/runs.csv, contrasts.csv, replication.csv
"""
from __future__ import annotations
import hashlib, json
import pandas as pd

import score_seeds as SS
import mbg2
import run as RUN
import score as S

REC = RUN.HERE / "prereg_mbg2.json"


def check() -> None:
    SS.check()
    rec = json.loads(REC.read_text())
    for f, h in {**rec["code"], **rec["inputs"]}.items():
        if hashlib.sha256((RUN.HERE / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f"{f} changed after the freeze")


def main() -> None:
    check()
    pairs = json.loads(REC.read_text())["contrasts"]["guidance_budget"]
    new = pd.DataFrame([r for g in mbg2.NEW for r in S.scored(g)])
    d = pd.concat([new, pd.read_csv(RUN.HERE / "results/seeds/runs.csv")], ignore_index=True)
    out = RUN.HERE / "results/mbg2"
    out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "runs.csv", index=False)
    c = pd.concat([S.contrasts(d, {"contrasts": {"guidance_budget": ab}}).assign(gen_seed=int(s)) for s, ab in pairs.items()],
                  ignore_index=True)
    c.round(3).to_csv(out / "contrasts.csv", index=False)
    f = c.groupby(["contrast", "species", "gen_seed"]).apply(SS.finding).unstack("gen_seed")
    f["replicated"] = f.nunique(axis=1).eq(1) & f[0].ne("none")
    f.to_csv(out / "replication.csv")
    print(c.round(2).to_string(index=False), f.to_string(), sep="\n\n")


if __name__ == "__main__":
    main()

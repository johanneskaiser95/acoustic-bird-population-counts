#!/usr/bin/env python3
"""WP-P-01: the flock correction on counters that played no part in finding it. So far it was only tested on the checkpoints of the finding;
G-10 trained 23 more flamingo counters (A original recipe 10, B half generated 10, C only generated 3).

    $PY confirm/counters.py prereg      -> confirm/counters_prereg.json
    $PY confirm/counters.py evaluate    -> results/confirm_counters.csv, confirm_counters.json
Limit: the same 6 aviaries; this tests the counter, not the sample of aviaries.
"""
from __future__ import annotations
import argparse, json
import pandas as pd
from common import C, RES, SP, SYNTHAUG, errors, flock_table, freeze, frozen, p99_of

RULE = dict(comparison="crnn+tail (with factor) vs crnn+tail+plain, per counter, seeds as trained",
            criterion="flock strictly better in >= 80 % of the counters, per arm, on eval and on dev",
            arms="A, B, C of data/mix/synthaug/models/flamingo_<arm>_seed*")


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["prereg", "evaluate"])
    if ap.parse_args().step == "prereg":
        return freeze(__file__, RULE)
    frozen(__file__)
    t, rows = flock_table(), []
    for d in sorted((SYNTHAUG / "models").glob(f"{SP}_*_seed*")):
        arm, seed = d.name.split("_")[1], int(d.name.split("seed")[1])
        stat = t.aviary.map(lambda a: p99_of(SYNTHAUG / "models", d.name, a))
        for run, feat in (("crnn+tail+plain", stat), ("crnn+tail", stat * (1 + t.fi * t.occ ** 2))):
            e = errors(t, feat)
            rows.append(dict(arm=arm, seed=seed, run=run, dev_mae=e[e.split == "dev"].err.mean(), eval_mae=e[e.split == "eval"].err.mean()))
    r = pd.DataFrame(rows)
    r.to_csv(RES / "confirm_counters.csv", index=False)
    out = {}
    for arm, g in r.groupby("arm"):
        p = g.pivot(index="seed", columns="run")
        share = {m: float((p[(m, "crnn+tail")] < p[(m, "crnn+tail+plain")]).mean()) for m in ("dev_mae", "eval_mae")}
        out[arm] = dict(counters=len(p), better_share=share, passed=all(v >= 0.8 for v in share.values()),
                        mean={m: {x: float(p[(m, x)].mean()) for x in ("crnn+tail+plain", "crnn+tail")} for m in ("dev_mae", "eval_mae")})
    (RES / "confirm_counters.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

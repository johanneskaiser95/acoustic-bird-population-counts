#!/usr/bin/env python3
"""Flamingo `crnn+tail` with and without `plain`, per single CRNN seed 0-9 (new_approach/models/flamingo_seed*).

Why: one flamingo counter seed moves eval by 4-6 MAE (WP-K-107), the size of the flock-correction effect in the
3-seed runs; a switch effect counts only if it has the same sign on (nearly) every seed.

    $PY seeds.py                    -> results/flamingo_flock_seeds.csv
"""
from __future__ import annotations
import numpy as np, pandas as pd
import config as C, s2_aviary as S2, s3_estimate as S3

SP = "flamingo"


def main() -> None:
    f, rows = S2.baseline_features(), []
    for seed in range(10):
        d = []
        for av in C.aviaries(SP):
            b = f.loc[(av, C.SPECIES[SP])]
            d.append(dict(aviary=av, split=av.split("_")[0], true_count=(C.DEV[SP] | C.EVAL[SP])[av],
                          stat=S2.TAILF[C.TAIL[SP]](pd.read_csv(C.MODELS / f"{SP}_seed{seed}" / f"clips_{av}.csv")["count"].to_numpy()),
                          flock=1 + b.flock_index * b.positive_audio_fraction ** 2))
        d = pd.DataFrame(d)
        for run, feat in (("crnn+tail+plain", d.stat), ("crnn+tail", d.stat * d.flock)):
            e = S3.estimate(d.assign(feature=feat)).assign(seed=seed, run=run)
            rows.append(e.assign(abs_err=(e.predicted_count - e.true_count).abs()))
    r = pd.concat(rows)
    r.to_csv(C.RESULTS / "flamingo_flock_seeds.csv", index=False)
    m = r.groupby(["run", "seed", "split"]).abs_err.mean().unstack(["run", "split"])
    print(m.round(2).to_string())
    better = {s: int((m[("crnn+tail", s)] < m[("crnn+tail+plain", s)]).sum()) for s in ("dev", "eval")}
    print(f"\nflock correction better: dev {better['dev']}/10, eval {better['eval']}/10 seeds · mean "
          + " · ".join(f"{run} dev {m[(run, 'dev')].mean():.2f} eval {m[(run, 'eval')].mean():.2f}"
                       for run in ("crnn+tail+plain", "crnn+tail")))


if __name__ == "__main__":
    main()

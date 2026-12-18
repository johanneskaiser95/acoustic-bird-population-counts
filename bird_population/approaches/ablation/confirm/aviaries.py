#!/usr/bin/env python3
"""WP-P-03: uncertainty over the aviaries instead of the seeds, descriptive (eval is known). The seed bootstrap only measures the counter;
the eval gain hangs on eval_aviary_4, and this should stand in the open.

    $PY confirm/aviaries.py     -> results/confirm_aviaries.csv (jackknife, recalibrated), confirm_aviaries_bootstrap.csv (scored rows resampled)
"""
from __future__ import annotations
import numpy as np, pandas as pd
from common import C, RES, SP, errors, flock_table, p99_of

SEED_SETS = {"tripel_0-2": (0, 1, 2), "seeds_0-9": tuple(range(10))}
BOOT = 10_000


def stat(t: pd.DataFrame, seeds) -> pd.Series:
    return pd.Series(np.median([[p99_of(C.MODELS, f"{SP}_seed{s}", a) for a in t.aviary] for s in seeds], 0), index=t.index)


def score(t: pd.DataFrame, s: pd.Series) -> pd.DataFrame:
    p, f = errors(t, s), errors(t, s * (1 + t.fi * t.occ ** 2))
    return pd.DataFrame(dict(aviary=t.aviary.to_numpy(), split=t.split.to_numpy(), n=t.true_count.to_numpy(), err_plain=p.err.to_numpy(), err_flock=f.err.to_numpy(),
                             pred_plain=p.predicted_count.to_numpy(), pred_flock=f.predicted_count.to_numpy()))


def main() -> None:
    t, jack, boot = flock_table(), [], []
    rng = np.random.default_rng(0)
    for name, seeds in SEED_SETS.items():
        s = stat(t, seeds)
        full = score(t, s).assign(left_out="none", seeds=name)
        jack.append(full)
        for i in t.index:
            k = t.drop(i)
            if (k.split == "dev").sum() < 2:
                continue
            jack.append(score(k.reset_index(drop=True), s.drop(i).reset_index(drop=True)).assign(left_out=t.aviary[i], seeds=name))
        for split, g in {"all": full, "eval": full[full.split == "eval"], "dev": full[full.split == "dev"]}.items():
            d = (g.err_flock - g.err_plain).to_numpy()
            m = d[rng.integers(0, len(d), (BOOT, len(d)))].mean(1)
            boot.append(dict(seeds=name, rows=split, n=len(d), mean_delta=d.mean(), lo95=np.percentile(m, 2.5), hi95=np.percentile(m, 97.5), share_flock_better=float((m < 0).mean())))
    j = pd.concat(jack)
    j.round(3).to_csv(RES / "confirm_aviaries.csv", index=False)
    b = pd.DataFrame(boot).round(3)
    b.to_csv(RES / "confirm_aviaries_bootstrap.csv", index=False)
    print(j.groupby(["seeds", "left_out", "split"])[["err_plain", "err_flock"]].mean().round(2).to_string())
    print(b.to_string(index=False))


if __name__ == "__main__":
    main()

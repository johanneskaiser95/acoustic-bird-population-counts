#!/usr/bin/env python3
"""WP-P-04: does the flock factor's effect hang on occupancy (the hypothesis) or on the flock index? Forms of the factor on the CRNN p99,
dev leave-one-out only. No eval row is computed or saved: a new variant could only go through an independent check (P-05).

    $PY confirm/factor.py       -> results/confirm_factor_dev.csv
"""
from __future__ import annotations
import numpy as np, pandas as pd
from common import C, RES, SP, errors, flock_table, p99_of

FORMS = {"none": lambda t: 1.0, "1+FI*occ^2": lambda t: 1 + t.fi * t.occ ** 2, "1+occ^2": lambda t: 1 + t.occ ** 2, "occ": lambda t: t.occ, "FI": lambda t: t.fi, "1+FI": lambda t: 1 + t.fi}


def main() -> None:
    t = flock_table().query("split == 'dev'").reset_index(drop=True)
    p99 = {s: t.aviary.map(lambda a: p99_of(C.MODELS, f"{SP}_seed{s}", a)) for s in range(10)}
    med = pd.Series(np.median([p99[s] for s in C.SEEDS], 0))
    rows = []
    for name, f in FORMS.items():
        fac = f(t)
        e = errors(t, med * fac)
        per_seed = [errors(t, p99[s] * fac).err.mean() for s in p99]
        rows.append(dict(form=name, dev_mae_seeds_0_2=e.err.mean(), dev_mae_per_seed_mean=np.mean(per_seed), dev_mae_per_seed_sd=np.std(per_seed, ddof=1),
                         **{f"pred_{a}": p for a, p in zip(e.aviary, e.predicted_count)}))
    r = pd.DataFrame(rows).round(3)
    r.to_csv(RES / "confirm_factor_dev.csv", index=False)
    print(r.to_string(index=False))


if __name__ == "__main__":
    main()

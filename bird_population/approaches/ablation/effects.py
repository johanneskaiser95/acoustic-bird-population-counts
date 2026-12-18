#!/usr/bin/env python3
"""What each switch does to the error, from results/factorial.csv (run.py --all first). Negative = lower MAE.

    main          mean MAE of the 8 runs with the switch on - mean of the 8 with it off
    from_base     baseline + this switch alone - baseline
    in_reference  reference with this switch flipped - reference (+ = the reference's choice is the better one)
    interactions  effect of A with B on - effect of A with B off, for every pair

dev = leave-one-aviary-out on 4 (flamingo) or 2 dev aviaries, eval = 2 rows per species: single effects of a few
counts are within what one aviary moves; read them together with the per-run table, not alone.

    $PY effects.py                  -> results/effects.csv, results/interactions.csv
"""
from __future__ import annotations
import itertools
import pandas as pd
import config as C


def main() -> None:
    f = pd.read_csv(C.RESULTS / "factorial.csv")
    eff, inter = [], []
    for sp in C.SPECIES:
        g = f[f.species == sp].set_index(list(C.SWITCHES))
        ref = tuple(int(s in C.REFERENCE[sp]) for s in C.SWITCHES)
        for metric in ("dev_mae", "eval_mae"):
            m = g[metric]
            for i, s in enumerate(C.SWITCHES):
                lvl = m.index.get_level_values(s)
                base1 = tuple(int(j == i) for j in range(len(C.SWITCHES)))
                flip = tuple(b ^ (j == i) for j, b in enumerate(ref))
                eff.append(dict(species=sp, metric=metric, switch=s, main=m[lvl == 1].mean() - m[lvl == 0].mean(),
                                from_base=m[base1] - m[(0, 0, 0, 0)],
                                in_reference=m[flip] - m[ref]))
            for a, b in itertools.combinations(C.SWITCHES, 2):
                la, lb = m.index.get_level_values(a), m.index.get_level_values(b)
                on = m[(la == 1) & (lb == 1)].mean() - m[(la == 0) & (lb == 1)].mean()
                off = m[(la == 1) & (lb == 0)].mean() - m[(la == 0) & (lb == 0)].mean()
                inter.append(dict(species=sp, metric=metric, a=a, b=b, effect_a_with_b=on, effect_a_without_b=off,
                                  interaction=on - off))
    e, i = pd.DataFrame(eff).round(3), pd.DataFrame(inter).round(3)
    e.to_csv(C.RESULTS / "effects.csv", index=False)
    i.to_csv(C.RESULTS / "interactions.csv", index=False)
    print("main/from_base: - = the switch lowers the MAE · in_reference: + = flipping it away from new_approach hurts\n")
    for sp in C.SPECIES:
        t = e[e.species == sp].pivot(index="switch", columns="metric", values=["main", "from_base", "in_reference"])
        print(f"== {sp} (reference: {C.name(C.REFERENCE[sp])})")
        print(t.reindex(list(C.SWITCHES)).to_string(), "\n")
    top = i[i.interaction.abs() >= 5].sort_values(["species", "metric", "interaction"])
    print("interactions with |effect| >= 5 MAE:\n" + (top.to_string(index=False) if len(top) else "  none"))


if __name__ == "__main__":
    main()

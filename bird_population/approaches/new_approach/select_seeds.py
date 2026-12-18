#!/usr/bin/env python3
"""select.py once per CRNN seed and once over all seeds (WP-V-07): the seed distribution of the reference.

select.py never uses a single network. clip_vals computes each clip statistic per seed and aviary and hands the
MEDIAN OVER ITS THREE SEEDS to the one-parameter rate; the 20-candidate dev-LOO selection runs on those pooled
values. The reference 6.33 is therefore one 3-seed ensemble. "One seed" here = CLIPDIR restricted to that seed's
model directory; candidates, dev-LOO selection and tie-break are select.py's own, unchanged.

  select_seed   select.py on seed k alone -- the selection itself may change with the seed
  select_fixed  the reference's chosen candidates (summary.json) on seed k alone -- counter noise only
  select_ens<n> select.py on all n seeds, pooled by the median exactly as the reference pools three

    ./select_seeds.py        -> results/seeds/{rows.json, table.csv}   (rows.json is read by ../compare_all.py)
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts_tmp_results"))
import compare_all as C                                    # noqa: E402  (the scorer's own row builder)

S = C.na_select()
KEY = {"Greater flamingo": "flamingo", "Red-billed quelea": "quelea", "Hadada ibis": "ibis"}
SEEDS = sorted(set.intersection(*[{int(p.name.rsplit("seed", 1)[1]) for p in (HERE / "models").glob(f"{k}_seed*")
                                   if len(list(p.glob("clips_*.csv"))) == len(S.DEV[sp]) + len(S.EVAL[sp])}
                                  for sp, k in KEY.items()]))
REF = json.loads((HERE / "summary.json").read_text())["chosen"]


def ranked(sp: str, dirs: list[Path]) -> list[dict]:
    old, S.CLIPDIR[sp] = S.CLIPDIR[sp], dirs
    try:
        return sorted(S.candidates(sp), key=lambda c: (c["dev"], c["spread"]))
    finally:
        S.CLIPDIR[sp] = old


def main() -> None:
    rows, table = [], []
    for sp, key in KEY.items():
        best = ranked(sp, S.CLIPDIR[sp])[0]                # seeds 0-2 must give back the published reference
        assert best["name"] == REF[sp]["name"] and best["pred"] == REF[sp]["pred"], (sp, best["name"])
        runs = [(k, [HERE / "models" / f"{key}_seed{k}"]) for k in SEEDS] + [(None, [HERE / "models" / f"{key}_seed{k}" for k in SEEDS])]
        for k, dirs in runs:
            cs = ranked(sp, dirs)
            picks = [("select_seed", cs[0]), ("select_fixed", next(c for c in cs if c["name"] == REF[sp]["name"]))] \
                if k is not None else [(f"select_ens{len(SEEDS)}", cs[0])]
            for var, c in picks:
                rows += [C.R(a, sp, v, "eval", var, c["name"], k) for a, v in c["pred"].items()]
                rows += [r for r in C.na_rows(S, sp, c, dirs, var, k)            # day rows: ibis only, as the
                         if r["level"] == "aviary" or sp == "Hadada ibis"]       # scorer's day columns expect
                table.append({"variant": var, "seed": k, "species": sp, "candidate": c["name"], "dev_loo": c["dev"],
                              "spread": c["spread"], "eval_mae": c["eval"], "pred": "/".join(map(str, c["pred"].values()))})
    out = HERE / "results/seeds"; out.mkdir(parents=True, exist_ok=True)
    (out / "rows.json").write_text("[\n" + ",\n".join(json.dumps(r) for r in rows) + "\n]\n")
    t = pd.DataFrame(table).astype({"seed": "Int64"})
    t.round(4).to_csv(out / "table.csv", index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()

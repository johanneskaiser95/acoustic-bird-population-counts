#!/usr/bin/env python3
"""Eval run (WP-C5-06): both candidates and `main` on the six eval target rows.

Inputs come from the frozen eval steps (`coherence.py clips|summary --eval`,
`directions.py windows|count --eval`), parameters from results/params.json (fitted on
dev only). coherence: flamingo eval_4 / eval_8 (stereo) = CRNN p99 / MSC / dev rate;
lowerbound: max(reference, ceil p99 directions) on the stereo rows; every other row
(quelea eval_1 dual-mono, species without a coherence rate) = the reference, marked
as fallback. `main` = params["main"]. Refuses to run unless results/main/preregistration.json
matches (the tag directions.py and coherence.py check); eval truth is never read.

    ./evaltest.py   -> results/eval.csv, eval rows in predictions.csv
"""
from __future__ import annotations
import importlib.util, json
import numpy as np, pandas as pd

from devtest import COLS, SP, p99_flamingo
from directions import EVAL_ROWS, HERE, RES, ROOT

spec = importlib.util.spec_from_file_location("freeze", ROOT / "approaches/archived/custom_1/freeze.py")
freeze = importlib.util.module_from_spec(spec); spec.loader.exec_module(freeze)
EVAL = {"flamingo": ("eval_aviary_4", "eval_aviary_8"), "quelea": ("eval_aviary_1", "eval_aviary_2"),
        "hadada": ("eval_aviary_6", "eval_aviary_7")}


def reference() -> pd.DataFrame:
    s = json.loads((ROOT / "approaches/new_approach/summary.json").read_text())
    return pd.DataFrame(s["rows"]).set_index(["aviary_id", "species"]).pred


def main():
    freeze.check(HERE, "main", current=["*.py"], log=True)
    par = json.loads((RES / "params.json").read_text())
    ref = reference()
    coh = pd.read_csv(RES / "coherence_eval.csv").query("day == 'all'").set_index(["species", "aviary"])
    dirs = pd.read_csv(RES / "directions_eval.csv").query("set == 'target' and day == 'all'").set_index(["species", "aviary"])
    stereo, rate = set(EVAL_ROWS), par["coherence"]["rate"]
    rows = []
    for sp, avs in EVAL.items():
        for a in avs:
            rp, st = int(ref[(a, SP[sp])]), (sp, a) in stereo
            bound = int(np.ceil(dirs.loc[(sp, a), "dirs_p99"])) if st else np.nan
            rows.append(dict(species=sp, aviary=a, variant="lowerbound", stereo=st, fallback=not st, ref=rp, bound=bound,
                             pred=max(rp, bound) if st else rp))
            if sp == par["coherence"]["species"] and st:
                v, msc = p99_flamingo(a), coh.loc[(sp, a), "coh_med"]
                rows.append(dict(species=sp, aviary=a, variant="coherence", stereo=True, fallback=False, ref=rp, v=v, msc=msc,
                                 rate=rate, n_target=coh.loc[(sp, a), "n_target"], pred=max(int(round(v / msc / rate)), 0)))
            else:
                rows.append(dict(species=sp, aviary=a, variant="coherence", stereo=st, fallback=True, ref=rp, pred=rp))
    d = pd.DataFrame(rows)
    d.to_csv(RES / "eval.csv", index=False, float_format="%.4g")
    meth = {"lowerbound": "max(reference, ceil p99 directions/clip)", "coherence": "CRNN p99 / MSC 400-1500 Hz, rate from dev_4 + dev_6"}
    out = []
    for r in d.itertuples():
        m = f"fallback reference ({'mono/defect' if not r.stereo else 'not identifiable, one stereo dev row'})" if r.fallback else meth[r.variant]
        out += [dict(aviary_id=r.aviary, species=SP[r.species], split="eval", level="aviary", day=None, predicted_count=int(r.pred),
                     lo95=None, hi95=None, seed=None, variant=v, method=m)
                for v in [r.variant] + (["main"] if r.variant == par["main"] else [])]
    old = pd.read_csv(HERE / "predictions.csv", dtype={"day": str, "variant": str})
    pd.concat([old[old.split != "eval"], pd.DataFrame(out, columns=COLS)]).to_csv(HERE / "predictions.csv", index=False)
    pd.set_option("display.width", 250)
    print(d.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    print(f"{len(out)} eval rows -> predictions.csv; main = {par['main']}")


if __name__ == "__main__":
    main()

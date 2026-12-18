#!/usr/bin/env python3
"""Eval run (WP-C3-06): every pre-registered variant fitted on all 44 dev pairs, applied to the eval pairs.

Primary = C-b-G (WP-C3-04); the other 11 variants, c0 (baseline logic, per species, only
species with a dev point) and nofeature are reported next to it. Eval features come from
`features.py --split eval --freeze-tag eval` (after the freeze check). The 27 pairs in
eval_3/5/9/10 have no ARIA run -> listed as not available, never predicted. The eval
count column that pairs.csv carries is dropped before predicting. Refuses to run unless
results/eval/preregistration.json matches.

    ./evaltest.py   -> results/eval.csv (pair x variant), eval rows in predictions.csv
"""
from __future__ import annotations
import importlib.util
import numpy as np, pandas as pd
import features as F
import model as M
from loao import PRIMARY, RES

spec = importlib.util.spec_from_file_location("freeze", F.ROOT / "approaches/archived/custom_1/freeze.py")
freeze = importlib.util.module_from_spec(spec); spec.loader.exec_module(freeze)
VARIANTS = [f"{a}-{b}-{c}" for a in "RC" for b in "abc" for c in "GX"] + ["c0"]
NA = "nicht verfügbar (keine ARIA-Detektionen)"
KEY = ["aviary", "species", "group", "is_target"]


def main():
    freeze.check(F.HERE, "eval", current=["*.py"], log=True)
    d = pd.read_csv(F.HERE / "features_all_species.csv").query("level == 'aviary'").reset_index(drop=True)
    e = pd.read_csv(RES / "eval/features_eval.csv").query("level == 'aviary'").reset_index(drop=True)
    e["count"] = np.nan                                                      # truth never enters a prediction
    out = []
    for v in VARIANTS + ["nofeature"]:
        if v in ("c0", "nofeature"):
            p = (M.baseline_logic if v == "c0" else M.null_logic)(d, e)
        else:
            direction, stage, grouping = v.split("-")
            p = M.predict(M.fit(d, direction, stage, grouping), e)
        out.append(e[KEY].join(p).assign(variant=v, pred_int=p.pred.round().astype("Int64"),
                                         status=np.where(p.pred.isna(), "keine dev-Punkte der Art (c0)", "ok")))
    pairs = pd.read_csv(F.HERE / "pairs.csv").query("split == 'eval' and has_detections == 0")
    miss = pairs[KEY].assign(variant="all", status=NA)
    r = pd.concat(out + [miss], ignore_index=True)
    r.round(4).to_csv(RES / "eval.csv", index=False)

    ok = r[(r.variant.isin(VARIANTS)) & r.pred_int.notna()]
    uni = pd.DataFrame(dict(aviary_id=ok.aviary, species=ok.species, split="eval", level="aviary", day=None,
                            predicted_count=ok.pred_int, lo95=ok.lo95.round(1), hi95=ok.hi95.round(1), seed=None,
                            variant=ok.variant, method="custom_3 " + ok.variant + " on log CWR, fitted on all 44 dev pairs"))
    old = pd.read_csv(F.HERE / "predictions.csv", dtype={"day": str, "variant": str})
    pd.concat([old[old.split != "eval"], uni]).to_csv(F.HERE / "predictions.csv", index=False)
    pd.set_option("display.width", 220)
    t = r[(r.variant == PRIMARY) & (r.is_target == 1)]
    print(t[["aviary", "species", "pred_int", "lo95", "hi95", "b_floored"]].round(1).to_string(index=False))
    print(f"{len(uni)} eval rows -> predictions.csv; {len(e)} eval pairs with features, {len(miss)} {NA}")


if __name__ == "__main__":
    main()

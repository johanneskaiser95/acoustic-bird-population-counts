#!/usr/bin/env python3
"""Leave-one-AVIARY-out on dev (WP-C3-05): all pairs of an aviary leave together, because species
of one aviary share its activity level and microphone; a pair-wise LOO would leak that.

    ./loao.py   -> results/loao_dev.csv (variant x row set), results/loao_predictions.csv,
                   predictions.csv (unified format, split = dev = this LOAO, level aviary)

Variants as pre-registered in WP-C3-04: direction R/C x stage a/b/c x grouping G/X, reference c0
(baseline logic on the same feature; unseen species -> no prediction), primary C-b-G. "nofeature" (no
feature: geometric mean N of the species, else its group, in training) shows what the feature adds. Sensitivity for the primary only: fit set
without pairs whose rate is not above the false-detection floor (WP-C3-03), and dev_5 + dev_6 out
together (identical populations, other recording). Rows are rounded to whole birds before scoring.
"""
from __future__ import annotations
import numpy as np, pandas as pd
import model as M
import features as F

RES = F.HERE / "results"
TARGETS = {"Greater flamingo": "flamingo", "Red-billed quelea": "quelea", "Hadada ibis": "ibis"}
PRIMARY = "C-b-G"
REF = {"baseline (unified scorer, our reproduction)": 13.625, "baseline (upstream README)": 11.50,
       "new_approach select (reference)": 9.25}


def folds(d: pd.DataFrame, together: tuple = ()) -> list[list[str]]:
    rest = [[a] for a in sorted(d.aviary.unique()) if a not in together]
    return rest + ([list(together)] if together else [])


def run(d: pd.DataFrame, variant: str, fit_mask: pd.Series | None = None, together: tuple = ()) -> pd.DataFrame:
    out = []
    for out_av in folds(d, together):
        test = d[d.aviary.isin(out_av)]
        train = d[~d.aviary.isin(out_av) & (True if fit_mask is None else fit_mask)]
        if variant in ("c0", "nofeature"):
            p = (M.baseline_logic if variant == "c0" else M.null_logic)(train, test)
        else:
            direction, stage, grouping = variant.split("-")
            p = M.predict(M.fit(train, direction, stage, grouping), test)
        out.append(test[["aviary", "species", "count", "group", "is_target"]].join(p))
    r = pd.concat(out)
    pr = r.pred.round()                                                      # c0: NaN for unseen species
    r["pred_int"] = pr.astype("Int64")
    r["abs_err"] = (pr - r["count"]).abs()
    r["abs_log_err"] = np.abs(np.log(pr / r["count"]))
    return r.assign(variant=variant)


def table(r: pd.DataFrame) -> dict:
    sets = {"targets": r.is_target == 1, **{k: r.species == s for s, k in TARGETS.items()},
            "all": r.index == r.index, "nontarget": r.is_target == 0, "chorus": r.group == "chorus",
            "sparse": r.group == "sparse"}
    out = {f"mae_{k}": r[m].abs_err.mean() for k, m in sets.items()}
    out.update(n_all=int(r.abs_err.notna().sum()), male_all=r.abs_log_err.mean(), male_nontarget=r[r.is_target == 0].abs_log_err.mean(),
               n_b_floored=int(r.b_floored.sum()),
               cover95_all=((r.lo95 <= r["count"]) & (r["count"] <= r.hi95)).mean() if r.lo95.notna().any() else np.nan)
    return out


def main() -> None:
    d = pd.read_csv(F.HERE / "features_all_species.csv").query("level == 'aviary'").reset_index(drop=True)
    fd = pd.read_csv(RES / "false_detections.csv").set_index(["aviary", "species"]).ratio_to_fp_max
    above = pd.Series([fd.get((a, s), np.nan) >= 1 for a, s in zip(d.aviary, d.species)], index=d.index)
    variants = [f"{a}-{b}-{c}" for a in "RC" for b in "abc" for c in "GX"] + ["c0"]
    runs = {v: run(d, v) for v in variants}
    runs["nofeature"] = run(d, "nofeature")
    runs[f"{PRIMARY} floor-filtered fit"] = run(d, PRIMARY, fit_mask=above).assign(variant=f"{PRIMARY} floor-filtered fit")
    runs[f"{PRIMARY} dev_5+dev_6 out"] = run(d, PRIMARY, together=("dev_aviary_5", "dev_aviary_6")).assign(
        variant=f"{PRIMARY} dev_5+dev_6 out")
    tab = pd.DataFrame([dict(variant=v, **table(r)) for v, r in runs.items()])
    ref = tab.variant.isin(["c0", "nofeature"])
    tab.insert(1, "direction", tab.variant.str[0].where(~ref, ""))
    tab.insert(2, "stage", tab.variant.str.split("-").str[1].where(~ref, tab.variant))
    tab.round(4).to_csv(RES / "loao_dev.csv", index=False)
    allp = pd.concat(runs.values())
    allp.round(4).to_csv(RES / "loao_predictions.csv", index=False)

    main_runs = {v: r for v, r in runs.items() if v in variants}
    uni = pd.concat([pd.DataFrame(dict(aviary_id=r.aviary, species=r.species, split="dev", level="aviary", day=None,
                                       predicted_count=r.pred_int, lo95=r.lo95.round(1), hi95=r.hi95.round(1), seed=None,
                                       variant=v, method=f"custom_3 {v} on log CWR, leave-one-aviary-out"))
                     for v, r in main_runs.items()]).dropna(subset=["predicted_count"])
    uni.to_csv(F.HERE / "predictions.csv", index=False)

    pd.set_option("display.width", 220)
    cols = ["variant", "n_all", "mae_targets", "mae_flamingo", "mae_quelea", "mae_ibis", "mae_all", "mae_nontarget", "mae_chorus",
            "mae_sparse", "male_all", "n_b_floored", "cover95_all"]
    print(tab[cols].round(2).to_string(index=False))
    print("references (8 target rows):", REF)
    p = runs[PRIMARY]
    print(p[p.is_target == 1][["aviary", "species", "count", "pred_int", "lo95", "hi95"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()

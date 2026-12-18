#!/usr/bin/env python3
"""WP-P-05: independent data, the inventory pairs of archived/custom_3. Do counts of other chorus species get better with an occupancy factor
on the ARIA CWR? The one out-of-sample statement possible without new recordings. Occupancy only: the flock index would need scikit-maad on
all species (1-3 h), and WP-P-04 asks separately whether it matters.

    $PY confirm/inventory.py prereg      -> confirm/inventory_prereg.json
    $PY confirm/inventory.py evaluate    -> results/confirm_inventory.csv, confirm_inventory.json
Limit: ARIA is weak on rare zoo species, and the signal chain is not the CRNN's.
"""
from __future__ import annotations
import argparse, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from common import C, RES, freeze, frozen

FEATURES = C.APPR / "archived/custom_3/features_all_species.csv"
REPEATS = ("eval_aviary_1", "eval_aviary_2")     # the same birds as dev_aviary_1/3 (custom_3 README)
BOOT = 10_000
RULE = dict(pairs="level == aviary, group == chorus, is_target == 0 (the three challenge species took part in finding the effect), cwr > 0; eval without eval_aviary_1/2, which repeat dev_aviary_1/3",
            systems="A: rate on cwr. B: rate on cwr * (1 + occupancy^2)",
            rate="per species: mean of feature / count over its dev pairs; eval pairs of species without a dev pair are not scored",
            measure="|log(prediction / count)| per pair, prediction clipped to >= 1: counts span 1-195, an absolute error would be one aviary's largest species",
            test="paired over scored eval pairs: Wilcoxon two-sided; bootstrap over aviaries (clusters) 95 %, 10000 resamples, seed 0",
            criterion="B better: mean difference < 0, Wilcoxon p < 0.05 and the cluster interval below 0. Refuted if the interval lies above 0; otherwise undecided",
            secondary="MAE and the same on dev pairs, leave-one-aviary-out, descriptive")


def predictions(d: pd.DataFrame, feature: str) -> pd.Series:
    dev = d[d.split == "dev"]
    out = {}
    for i, r in d.iterrows():
        cal = dev[(dev.species == r.species) & (dev.aviary != r.aviary)]
        out[i] = max(r[feature] / (cal[feature] / cal["count"]).mean(), 1.0) if len(cal) else np.nan
    return pd.Series(out)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["prereg", "evaluate"])
    if ap.parse_args().step == "prereg":
        return freeze(__file__, RULE)
    frozen(__file__)
    d = pd.read_csv(FEATURES)
    d = d[(d.level == "aviary") & (d.group == "chorus") & (d.is_target == 0) & (d.cwr > 0) & ~d.aviary.isin(REPEATS)].reset_index(drop=True)
    d = d.assign(a=d.cwr, b=d.cwr * (1 + d.occupancy ** 2))
    for s in "ab":
        d[f"pred_{s}"] = predictions(d, s)
        d[f"logerr_{s}"] = np.abs(np.log(d[f"pred_{s}"] / d["count"]))
        d[f"abserr_{s}"] = (d[f"pred_{s}"] - d["count"]).abs()
    d["delta"] = d.logerr_b - d.logerr_a
    d.drop(columns=["a", "b"]).round(4).to_csv(RES / "confirm_inventory.csv", index=False)
    rng, out = np.random.default_rng(0), {}
    for split, g in d.dropna(subset=["delta"]).groupby("split"):
        by = [g[g.aviary == a].delta.to_numpy() for a in g.aviary.unique()]
        ms = [np.concatenate([by[i] for i in rng.integers(0, len(by), len(by))]).mean() for _ in range(BOOT)]
        lo, hi = float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))
        p = float(wilcoxon(g.delta).pvalue) if (g.delta != 0).any() else None
        out[split] = dict(pairs=len(g), aviaries=len(by), species=int(g.species.nunique()), logerr_a=float(g.logerr_a.mean()), logerr_b=float(g.logerr_b.mean()), mean_delta=float(g.delta.mean()),
                          cluster_ci95=[lo, hi], wilcoxon_p=p, mae_a=float(g.abserr_a.mean()), mae_b=float(g.abserr_b.mean()), better=int((g.delta < 0).sum()), worse=int((g.delta > 0).sum()))
    e = out.get("eval")
    out["verdict"] = "not_testable" if not e else ("confirmed" if e["mean_delta"] < 0 and (e["wilcoxon_p"] or 1) < 0.05 and e["cluster_ci95"][1] < 0 else "refuted" if e["cluster_ci95"][0] > 0 else "undecided")
    (RES / "confirm_inventory.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

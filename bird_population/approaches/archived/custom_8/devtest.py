#!/usr/bin/env python3
"""Dev-LOO of the baseline estimator on every cleaned feature table (WP-C8-04).

The model per species is fixed to the one the baseline picks on the uncleaned
features (flamingo fCWR, quelea CWR, ibis bout rate), so a variant cannot win by
switching model; the other baseline models are listed alongside (`fixed` = False).
The reference system reads ARIA only in its quelea row (baseline CWR, the same LOO);
its flamingo and ibis rows count calls with the CRNN and never see the detections.

    ./devtest.py      -> results/dev.csv, results/dev_fcwr.csv, predictions.csv (split=dev rows)
"""
from __future__ import annotations
import contextlib, importlib.util, io, sys
from pathlib import Path
import numpy as np, pandas as pd

import common as C
from clean import PROTOCOLS, VARIANTS

sys.path.insert(0, str(C.ROOT / "approaches/scripts_tmp_results"))
from summary_schema import COLS  # noqa: E402

spec = importlib.util.spec_from_file_location("baseline_estimator", C.BASE / "repo/estimator.py")
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)

FIXED = {"greater flamingo": "flock_corrected_cwr", "red billed quelea": "linear_coeff_cwr",
         "hadada ibis": "linear_coeff_bout_rate"}
FEAT = {"flock_corrected_cwr": "flock_corrected_cwr", "linear_coeff_cwr": "confidence_weighted_rate",
        "linear_coeff_bout_rate": "bout_rate_per_hour"}
TABLES = {("original", "-"): C.BASE / "features/stage2_features_aria.csv",
          **{(v, p): C.RES / f"features_{v}_{p}.csv" for v in VARIANTS for p in PROTOCOLS}}


def loo(path: Path) -> list[dict]:
    pts = E.load_stage2_features(str(path))
    rows = []
    for sp in sorted(E.TARGET_SPECIES):
        sp_pts = [p for p in pts if p.species == sp]
        with contextlib.redirect_stdout(io.StringIO()):
            res = E.analyze_species(sp, sp_pts)
        for model, (ps, yt, yp, m, _) in res.items():
            for p, t, y in zip(ps, yt, yp):
                rows.append(dict(species=p.species_display, model=model, fixed=FIXED[sp] == model,
                                 aviary=p.aviary, true=int(t), pred=y, abs_err=abs(y - t)))
    return rows


def main():
    rows = [dict(variant=v, protocol=p, **r) for (v, p), f in TABLES.items() for r in loo(f)]
    d = pd.DataFrame(rows)
    d.to_csv(C.RES / "dev.csv", index=False)

    base = pd.read_csv(TABLES[("original", "-")]).set_index(["aviary", "species"])
    ch = []
    for (v, p), f in TABLES.items():
        if v == "original":
            continue
        x = pd.read_csv(f).set_index(["aviary", "species"]).loc[base.index]
        for (av, sp), r in x.iterrows():
            ch.append(dict(variant=v, protocol=p, aviary=av, species=sp,
                           **{f"{c}_change_pct": round(100 * (r[c] / base.loc[(av, sp), c] - 1), 2)
                              for c in ("confidence_weighted_rate", "flock_corrected_cwr", "bout_rate_per_hour")}))
    pd.DataFrame(ch).to_csv(C.RES / "dev_fcwr.csv", index=False)

    mae = d.groupby(["variant", "protocol", "species", "model", "fixed"], sort=False).abs_err.mean().reset_index()
    fx = mae[mae.fixed].pivot_table(index=["variant", "protocol"], columns="species", values="abs_err", sort=False)
    fx["all 8 rows"] = d[d.fixed].groupby(["variant", "protocol"], sort=False).abs_err.mean()
    print("dev-LOO MAE, fixed baseline model per species\n" + fx.round(2).to_string())
    best = mae.loc[mae.groupby(["variant", "protocol", "species"], sort=False).abs_err.idxmin()]
    print("\nbest baseline model per species (selected on the same LOO -> optimistic)\n"
          + best.round(2).to_string(index=False))
    print("\nfCWR change vs uncleaned, % (flamingo)\n" + pd.DataFrame(ch).query("species == 'Greater flamingo'")
          .pivot_table(index=["variant", "protocol"], columns="aviary", values="flock_corrected_cwr_change_pct", sort=False)
          .to_string())

    pr = d[d.fixed & (d.variant != "original")]
    out = pd.DataFrame([dict(aviary_id=r.aviary, species=r.species, split="dev", level="aviary", day=None,
                             predicted_count=int(r.pred), lo95=None, hi95=None, seed=None,
                             variant=f"{r.variant}_{r.protocol}",
                             method=f"baseline {r.model} on {r.variant}/{r.protocol} detections (LOO)")
                        for r in pr.itertuples()], columns=COLS)
    out.to_csv(C.HERE / "predictions.csv", index=False)


if __name__ == "__main__":
    main()

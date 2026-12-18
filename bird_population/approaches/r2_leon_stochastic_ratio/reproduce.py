#!/usr/bin/env python3
"""Leon et al. (rank 2): population = a * (fCWR x estoc_banda) + b, calibrated on
the four flamingo dev aviaries; quelea and ibis stay on the baseline recipes.

Two calibrations are run side by side:
  upstream  -- the authors' own inputs (upstream/stage2_features.csv, their
               estoc json): must return their a, b, r and LOO MAE exactly.
  local     -- our re-detected fCWR (../baseline/features) with our estoc_banda.json.
Then eval: fCWR from ../baseline/features/stage2_features_eval.csv, estoc from
estoc_banda.json, S1 (baseline), S2 (power law), S3 (linear), scored against the
published ground truth.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "baseline"
sys.path.insert(0, str(BASE))
from predict_eval import RECIPE, fit_rates, predict, score, report  # noqa: E402

FLAM = ["dev_aviary_6", "dev_aviary_5", "dev_aviary_2", "dev_aviary_4"]
POP = {"dev_aviary_6": 52, "dev_aviary_5": 52, "dev_aviary_2": 107, "dev_aviary_4": 161}


def fcwr_of(features_csv: Path) -> dict[str, float]:
    df = pd.read_csv(features_csv)
    df = df[df.species == "Greater flamingo"].set_index("aviary")
    return df["flock_corrected_cwr"].to_dict()


def calibrate(tag: str, fcwr: dict, estoc: dict) -> dict:
    x = np.array([fcwr[a] * estoc[a] for a in FLAM]); y = np.array([POP[a] for a in FLAM])
    f = np.array([fcwr[a] for a in FLAM]); e = np.array([estoc[a] for a in FLAM])
    r = lambda v: np.corrcoef(v, y)[0, 1]
    a, b = np.polyfit(x, y, 1)
    # S2 power law: curve_fit in linear space (the notebook imports curve_fit for it)
    from scipy.optimize import curve_fit
    power = lambda v, c, k: c * v ** k
    s2 = tuple(float(t) for t in curve_fit(power, x, y, p0=(1.0, 1.0), maxfev=20000)[0])
    loo = {}
    for i, av in enumerate(FLAM):
        m = np.ones(4, bool); m[i] = False
        ai, bi = np.polyfit(x[m], y[m], 1)
        ci, ki = curve_fit(power, x[m], y[m], p0=(1.0, 1.0), maxfev=20000)[0]
        loo[av] = {"true": int(y[i]), "S3": int(round(ai * x[i] + bi)),
                   "S2": int(round(ci * x[i] ** ki))}
    mae = lambda key: float(np.mean([abs(v[key] - v["true"]) for v in loo.values()]))
    out = {"r_fcwr": r(f), "r_estoc": r(e), "r_product": r(x), "a": a, "b": b,
           "S2_coeff": s2[0], "S2_exp": s2[1], "loo": loo, "loo_mae_S3": mae("S3"), "loo_mae_S2": mae("S2"),
           "combined": dict(zip(FLAM, x.round(3).tolist()))}
    print(f"\n=== calibration: {tag} ===")
    for av in FLAM:
        print(f"  {av}: fCWR={fcwr[av]:9.2f}  estoc={estoc[av]:.6f}  product={fcwr[av]*estoc[av]:7.3f}  pop={POP[av]}")
    print(f"  r: fCWR {out['r_fcwr']:+.4f}  estoc {out['r_estoc']:+.4f}  product {out['r_product']:+.4f}")
    print(f"  S3 linear: a={a:.4f} b={b:.4f}   S2 power: {s2[0]:.4f} * x^{s2[1]:.4f}")
    print(f"  LOO flamingo MAE: S3 {out['loo_mae_S3']:.2f}   S2 {out['loo_mae_S2']:.2f}")
    for av, v in loo.items():
        print(f"    {av}: true {v['true']:3d}  S3 {v['S3']:3d} ({v['S3']-v['true']:+d})  S2 {v['S2']:3d} ({v['S2']-v['true']:+d})")
    return out


def main() -> None:
    estoc_local = json.loads((HERE / "estoc_banda.json").read_text())
    res = {"upstream": calibrate("upstream (authors' features + authors' estoc)",
                                 fcwr_of(HERE / "upstream/stage2_features.csv"),
                                 json.loads((HERE / "upstream/estoc_banda_flamingo_dev.json").read_text())),
           "local": calibrate("local (our ARIA re-detection + our estoc)",
                              fcwr_of(BASE / "features/stage2_features_aria.csv"), estoc_local)}
    ev_csv = BASE / "features/stage2_features_eval.csv"
    if ev_csv.exists() and all(k in estoc_local for k in ("eval_aviary_4", "eval_aviary_8")):
        dev, ev, gt = (pd.read_csv(BASE / "features/stage2_features_aria.csv"), pd.read_csv(ev_csv),
                       pd.read_csv(BASE / "repo/eval_ground_truth.csv"))
        base = predict(ev, fit_rates(dev, RECIPE), RECIPE)  # S1 for flamingo, baseline for the rest
        cal = res["local"]
        rows = []
        for _, r in base.iterrows():
            row = {"aviary_id": r.aviary_id, "species": r.species, "S1": r.predicted_count}
            if r.species == "Greater flamingo":
                x = r.feature_value * estoc_local[r.aviary_id]
                row["combined"] = x
                row["S3"] = max(round(cal["a"] * x + cal["b"]), 0)
                row["S2"] = max(round(cal["S2_coeff"] * x ** cal["S2_exp"]), 0)
            else:
                row["S3"] = row["S2"] = r.predicted_count
            rows.append(row)
        pred = pd.DataFrame(rows)
        print("\n=== eval (local calibration) ===")
        for sysname in ("S1", "S2", "S3"):
            m = score(pred.rename(columns={sysname: "predicted_count"})[["aviary_id", "species", "predicted_count"]], gt)
            print(f"\n--- {sysname} ---\n" + report(m))
            res[f"eval_{sysname}"] = m.to_dict(orient="records")
        pred.to_csv(HERE / "eval_predictions.csv", index=False)
        # Paper check: the report's own eval combined features (Sec. 3.5) through
        # its own S3 -- must give the leaderboard's flamingo MAE 23.50 (Table 6
        # prints 418/155, the 418 is a typo for 18).
        up = res["upstream"]; paper_x = {"eval_aviary_4": 19.425, "eval_aviary_8": 87.038}
        truth = {"eval_aviary_4": 11, "eval_aviary_8": 195}
        print("\n=== paper check: authors' eval combined features x authors' S3 ===")
        errs = []
        for av, x in paper_x.items():
            p = round(up["a"] * x + up["b"]); errs.append(abs(p - truth[av]))
            ours = pred.loc[pred.aviary_id == av, "combined"].iloc[0]
            print(f"  {av}: combined paper {x:7.3f} (ours {ours:7.3f}) -> S3 {p:4d}  true {truth[av]:3d}  ({p-truth[av]:+d})")
        print(f"  flamingo MAE {np.mean(errs):.2f}   (leaderboard: 23.50)")
        res["paper_check_flamingo_mae"] = float(np.mean(errs))
        # Authors' coefficients on our eval features: isolates the detector-run effect.
        print("\n=== authors' S3 coefficients x our eval combined features ===")
        for av in paper_x:
            x = pred.loc[pred.aviary_id == av, "combined"].iloc[0]; p = max(round(up["a"] * x + up["b"]), 0)
            print(f"  {av}: {p:4d}  true {truth[av]:3d}  ({p-truth[av]:+d})")
    else:
        print("\n(eval features / eval estoc not ready yet -- dev calibration only)")
    # Eval fCWR from the detector run with the authors' settings (detect_leon_settings.py).
    leon_csv = HERE / "features_leon/stage2_features_eval.csv"
    leon_dev = HERE / "features_leon/stage2_features_dev.csv"
    if leon_dev.exists():  # same detector on dev and eval: the only internally consistent variant
        res["leon_settings"] = calibrate("leon settings on dev (whitelist, min-conf 0.3) + our estoc", fcwr_of(leon_dev), estoc_local)
    if leon_csv.exists():
        truth = {"eval_aviary_4": 11, "eval_aviary_8": 195}
        fl = fcwr_of(leon_csv)
        print("\n=== eval with the authors' detector settings (whitelist, min-conf 0.3) ===")
        res["eval_leon_settings"] = {}
        cals = [("local", res["local"]), ("upstream", res["upstream"])]
        if "leon_settings" in res:
            cals.append(("leon_settings", res["leon_settings"]))
        for tag, cal in cals:
            errs3, errs2 = [], []
            print(f"  -- {tag} calibration --")
            for av, t in truth.items():
                x = fl[av] * estoc_local[av]
                p3 = max(round(cal["a"] * x + cal["b"]), 0); p2 = max(round(cal["S2_coeff"] * x ** cal["S2_exp"]), 0)
                errs3.append(abs(p3 - t)); errs2.append(abs(p2 - t))
                print(f"  {av}: fCWR {fl[av]:8.2f}  combined {x:7.3f}  S3 {p3:4d} ({p3-t:+d})  S2 {p2:4d} ({p2-t:+d})  true {t}")
                res["eval_leon_settings"][f"{tag}_{av}"] = {"fcwr": fl[av], "combined": x, "S3": p3, "S2": p2}
            print(f"  flamingo MAE: S3 {np.mean(errs3):.2f}  S2 {np.mean(errs2):.2f}")
            res["eval_leon_settings"][f"{tag}_mae_S3"] = float(np.mean(errs3))
            res["eval_leon_settings"][f"{tag}_mae_S2"] = float(np.mean(errs2))
    (HERE / "results.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()

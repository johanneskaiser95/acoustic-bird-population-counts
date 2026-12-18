#!/usr/bin/env python3
"""Apply the baseline's per-species coefficient models, fitted on all dev
aviaries, to eval feature rows and score them against the published eval
ground truth.

estimator.py only does leave-one-out on dev; the challenge submission needs the
full-dev fit applied to eval, which is this. The per-individual rate is the mean
of feature/population over the dev points, exactly as LinearCoefficientModel's
global_coeff; the prediction is feature/rate, rounded, floored at zero.

    ./predict_eval.py --dev features/stage2_features_aria.csv \
                      --eval features/stage2_features_eval.csv --out results/eval_predictions.csv
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
# Best model per species as picked by the baseline on dev (estimator.py priority list).
RECIPE = {
    "Greater flamingo": "flock_corrected_cwr",
    "Hadada ibis": "bout_rate_per_hour",
    "Red-billed quelea": "confidence_weighted_rate",
}


def fit_rates(dev: pd.DataFrame, recipe: dict[str, str]) -> dict[str, float]:
    rates = {}
    for sp, feat in recipe.items():
        d = dev[(dev.species == sp) & (dev.ground_truth_count > 0)]
        r = (d[feat] / d.ground_truth_count)
        r = r[np.isfinite(r) & (r > 0)]
        rates[sp] = float(r.mean())
    return rates


def predict(eval_df: pd.DataFrame, rates: dict[str, float], recipe: dict[str, str]) -> pd.DataFrame:
    rows = []
    for _, e in eval_df.iterrows():
        sp = e.species
        if sp not in recipe:
            continue
        v = e[recipe[sp]]
        pred = max(round(float(v / rates[sp])), 0) if np.isfinite(v) else np.nan
        rows.append({"aviary_id": e.aviary, "species": sp, "feature": recipe[sp],
                     "feature_value": v, "rate_per_individual": rates[sp], "predicted_count": pred})
    return pd.DataFrame(rows)


def score(pred: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    gt = gt[gt.is_target == 1][["aviary_id", "common_name", "count"]].rename(
        columns={"common_name": "species", "count": "true_count"})
    m = pred.merge(gt, on=["aviary_id", "species"], how="left")
    m["abs_err"] = (m.predicted_count - m.true_count).abs()
    return m


def report(m: pd.DataFrame) -> str:
    lines = [f"{'aviary':<15} {'species':<20} {'true':>5} {'pred':>5} {'err':>5}"]
    for _, r in m.sort_values(["species", "aviary_id"]).iterrows():
        lines.append(f"{r.aviary_id:<15} {r.species:<20} {r.true_count:5.0f} {r.predicted_count:5.0f} {r.predicted_count - r.true_count:+5.0f}")
    lines.append("")
    for sp, g in m.groupby("species"):
        lines.append(f"MAE {sp:<20} {g.abs_err.mean():6.2f}")
    lines.append(f"MAE {'all rows':<20} {m.abs_err.mean():6.2f}   (N={len(m)})")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True); ap.add_argument("--eval", required=True)
    ap.add_argument("--gt", default=str(HERE / "repo/eval_ground_truth.csv"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--recipe", default=None, help="JSON {species: feature} overriding the baseline picks")
    a = ap.parse_args()
    recipe = json.loads(a.recipe) if a.recipe else RECIPE
    dev, ev, gt = pd.read_csv(a.dev), pd.read_csv(a.eval), pd.read_csv(a.gt)
    rates = fit_rates(dev, recipe)
    m = score(predict(ev, rates, recipe), gt)
    m.to_csv(a.out, index=False)
    txt = "rates per individual: " + json.dumps({k: round(v, 4) for k, v in rates.items()}) + "\n\n" + report(m)
    Path(a.out).with_suffix(".txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

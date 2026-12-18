#!/usr/bin/env python3
"""Apply a trained CRNN to the species' evaluation aviaries and score it.

The rate r is fitted on *all* dev aviaries of the species (mean of mu/N) and
applied unchanged -- the same one-parameter stage 2 the dev evaluation uses in
its LOO folds, now with both dev points as training data.

    ./evaluate_eval.py quelea --checkpoint results/quelea_seed0/best.pt
"""
from __future__ import annotations
import argparse, json
from pathlib import Path

import numpy as np, pandas as pd, torch

from config import SPECIES, R1
import sys
sys.path.insert(0, str(R1))
from crnn import CRNN  # noqa: E402
from evaluate_dev import per_clip  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("species", choices=list(SPECIES))
    ap.add_argument("--checkpoint", required=True)
    a = ap.parse_args()
    cfg = SPECIES[a.species]
    ck = Path(a.checkpoint); out_dir = ck.parent
    model = CRNN().cuda(); model.load_state_dict(torch.load(ck, map_location="cuda")); model.eval()

    # rate from the dev aviaries (their clip files are already cached from the dev run)
    rates = []
    for av, pop in cfg["aviaries"].items():
        df = per_clip(model, av, out_dir / f"clips_{av}.csv")
        rates.append(float(df["count"].mean()) / pop)
    r = float(np.mean(rates))
    print(f"r aus {len(rates)} dev-Volieren = {r:.5f}  (einzeln: {', '.join(f'{x:.5f}' for x in rates)})")

    rows = []
    for av, true in cfg["eval_aviaries"].items():
        df = per_clip(model, av, out_dir / f"clips_{av}.csv")
        mu, sd = float(df["count"].mean()), float(df["count"].std())
        pred = max(round(mu / r), 0) if r > 0 else float("nan")
        rows.append({"aviary_id": av, "species": cfg["common"], "n_clips": len(df),
                     "mu": mu, "sigma": sd, "true_count": true, "predicted_count": pred,
                     "abs_err": abs(pred - true)})
        print(f"{av}: n={len(df):6d}  μ={mu:.4f}  σ={sd:.4f}  →  {pred:4d}   wahr {true:3d}  ({pred-true:+d})")
    m = pd.DataFrame(rows)
    mae = float(m.abs_err.mean())
    print(f"MAE {cfg['common']}: {mae:.2f}")
    m.to_csv(out_dir / "eval_predictions.csv", index=False)
    (out_dir / "eval_summary.json").write_text(json.dumps(
        {"species": a.species, "r": r, "mae": mae, "rows": rows}, indent=2, default=float))


if __name__ == "__main__":
    main()

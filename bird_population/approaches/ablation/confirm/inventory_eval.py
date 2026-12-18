#!/usr/bin/env python3
"""WP-P-05, evaluation: inventory.py under its frozen rule, on dev and eval pairs together.

inventory.py reads only features_all_species.csv, which by design of custom_3 holds the dev pairs; the eval pairs are in
results/eval/features_eval.csv. Its first evaluation therefore said not_testable. Rule and hash of inventory.py stay as frozen, only the input is joined here.

    $PY confirm/inventory_eval.py    -> results/confirm_inventory.csv, confirm_inventory.json
"""
from __future__ import annotations
import sys, tempfile
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import inventory as I  # noqa: E402

EVAL = I.C.APPR / "archived/custom_3/results/eval/features_eval.csv"

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        joined = Path(t) / "features.csv"
        pd.concat([pd.read_csv(I.FEATURES), pd.read_csv(EVAL)], ignore_index=True).to_csv(joined, index=False)
        I.FEATURES = joined
        sys.argv = ["inventory.py", "evaluate"]
        I.main()

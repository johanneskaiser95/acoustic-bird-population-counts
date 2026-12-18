#!/usr/bin/env python3
"""Normalize aria-inference detection CSVs to the feature_builder format.

aria-inference writes:
    File name,Start (s),End (s),Species,Confidence,Method

but feature_builder.py expects:
    File,Segment,Start,End,Species,Confidence,Method,Status

This converts every dev_aviary_*_detections.csv in the given directory
in place (idempotent — skips files already in the target format).

Usage: python normalize_detections.py <detections_dir>
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

TARGET_COLS = ["File", "Segment", "Start", "End", "Species",
               "Confidence", "Method", "Status"]


def normalize_one(csv: Path) -> str:
    df = pd.read_csv(csv)
    if list(df.columns) == TARGET_COLS:
        return "already normalized"
    if "File name" not in df.columns:
        return f"SKIP (unexpected columns: {list(df.columns)})"
    out = pd.DataFrame({
        "File":       df["File name"].map(lambda s: Path(s).name if isinstance(s, str) else s),
        "Segment":    0,
        "Start":      df["Start (s)"],
        "End":        df["End (s)"],
        "Species":    df["Species"],
        "Confidence": df["Confidence"],
        "Method":     df.get("Method", "Ensemble Voting"),
        "Status":     "success",
    })
    out.to_csv(csv, index=False)
    return f"normalized ({len(out)} rows)"


def main() -> None:
    det_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "baseline/detections/aria")
    csvs = sorted(det_dir.glob("*_detections.csv"))
    if not csvs:
        sys.exit(f"No detection CSVs in {det_dir}")
    for csv in csvs:
        print(f"  {csv.name}: {normalize_one(csv)}")


if __name__ == "__main__":
    main()

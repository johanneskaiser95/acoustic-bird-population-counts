#!/usr/bin/env python3
"""Cleaned ARIA detection CSVs in the original format (WP-C8-03).

    ./clean.py detections              -> detections_<variant>_<protocol>/<aviary>_detections.csv
    ./clean.py features [dev|eval]     -> results/features_<variant>_<protocol>[_eval].csv

Variants (present set from common.present, per protocol legal / oracle):
    filter   drop every row of an absent species
    remap    filter, but move an absent X's confidence to Y with P(Y | X) from
             confusion_map.json; an existing Y row in the clip is merged by max
    target   only the remap moves whose Y is a target species; nothing else touched

A clip whose rows are all dropped keeps one NO_PREDICTION row (confidence 0):
feature_builder counts audio hours from the clips present in the CSV, so without
it a filter would shrink every per-hour rate. Eval files are written for both
protocols; eval features are left to the frozen run (WP-C8-06).
"""
from __future__ import annotations
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
import common as C

VARIANTS, PROTOCOLS = ("filter", "remap", "target"), ("legal", "oracle")
COLS = ["File", "Segment", "Start", "End", "Species", "Confidence", "Method", "Status"]


def out_dir(variant: str, protocol: str) -> Path:
    return C.HERE / f"detections_{variant}_{protocol}"


def clean(d: pd.DataFrame, pres: set[str], cmap: dict, variant: str) -> pd.DataFrame:
    absent = ~d.Species.isin(pres)
    moves = {x: {y: p for y, p in ys.items() if y in pres and (variant != "target" or y in C.TARGETS)}
             for x, ys in cmap.items() if x not in pres and variant != "filter"}
    moved = []
    for x, ys in moves.items():
        rows = d[d.Species == x]
        for y, p in ys.items():
            moved.append(rows.assign(Species=y, Confidence=(rows.Confidence * p).round(4)))
    drop = absent if variant != "target" else d.Species.isin([x for x, ys in moves.items() if ys])
    keep = d[~drop]
    out = pd.concat([keep] + moved, ignore_index=True)
    if moved:  # max-merge Y rows per clip (File, Segment, Start, End)
        out = (out.sort_values("Confidence", ascending=False)
                  .drop_duplicates(["File", "Segment", "Start", "End", "Species"]))
    lost = d.drop_duplicates(["File", "Segment", "Start", "End"])
    lost = lost[~lost.File.isin(out.File)].assign(Species="NO_PREDICTION", Confidence=0.0)
    out = pd.concat([out, lost], ignore_index=True)
    order = {f: i for i, f in enumerate(d.File.drop_duplicates())}
    return out.sort_values(["File", "Confidence"], key=lambda s: s.map(order) if s.name == "File" else -s)[COLS]


def detections() -> pd.DataFrame:
    cmap = json.loads((C.HERE / "confusion_map.json").read_text())
    rows = []
    for av in C.DEV + C.EVAL:
        d = C.detections(av)
        for prot in PROTOCOLS:
            pres = C.present(av, prot)
            for var in VARIANTS:
                o = clean(d, pres, cmap, var)
                out_dir(var, prot).mkdir(exist_ok=True)
                o.to_csv(out_dir(var, prot) / f"{av}_detections.csv", index=False)
                real = o[o.Species != "NO_PREDICTION"]
                own = set(C.inventory().query("aviary_id == @av and is_target > 0").aria_label)
                rows.append(dict(aviary=av, protocol=prot, variant=var, rows_original=len(d), rows=len(o),
                                 placeholders=len(o) - len(real), ratio=round(len(o) / len(d), 4),
                                 clips_original=d.File.nunique(), clips=o.File.nunique(),
                                 target_rows=int(real.Species.isin(own).sum()),
                                 target_rows_original=int(d.Species.isin(own).sum()),
                                 target_conf_sum=round(real[real.Species.isin(own)].Confidence.sum(), 1),
                                 target_conf_sum_original=round(d[d.Species.isin(own)].Confidence.sum(), 1)))
    s = pd.DataFrame(rows)
    s.to_csv(C.RES / "clean_rows.csv", index=False)
    return s


def features(split: str = "dev") -> None:
    """Baseline feature builder per variant x protocol, same call as run_baseline.py step 3."""
    sys.path.insert(0, str(C.BASE))
    from run_baseline import DATA, VENV, gpu_env  # noqa: E402
    env, avs = gpu_env(), (C.DEV if split == "dev" else C.EVAL)
    gt, cfg = (("ground_truth.csv", "aviary_config.json") if split == "dev"
               else ("eval_ground_truth.csv", "eval_aviary_config.json"))
    scratch = Path(os.environ.get("C8_SCRATCH", C.RES / "_feature_dirs"))

    def run(vp):
        var, prot = vp
        src = scratch / f"{var}_{prot}_{split}"   # feature_builder reads every CSV in the dir
        src.mkdir(parents=True, exist_ok=True)
        for av in avs:
            link = src / f"{av}_detections.csv"
            if not link.exists():
                link.symlink_to(out_dir(var, prot) / link.name)
        out = C.RES / f"features_{var}_{prot}{'' if split == 'dev' else '_eval'}.csv"
        if out.exists() and out.stat().st_size > 0:
            return f"[skip] {out.name}"
        with open(C.RES / f"log_features_{var}_{prot}_{split}.txt", "w") as log:
            subprocess.run([VENV / "bin/python", C.BASE / "repo/feature_builder.py", "--detections-dir", src,
                            "--aviary-csv", C.BASE / "repo" / gt, "--aviary-config", C.BASE / "repo" / cfg,
                            "--audio-root", DATA, "--device", "cuda", "--workers", "6", "--output", out],
                           check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
        return f"done {out.name}"

    with ThreadPoolExecutor(6) as pool:
        for msg in pool.map(run, [(v, p) for v in VARIANTS for p in PROTOCOLS]):
            print(msg, flush=True)


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "detections"
    if step == "detections":
        print(detections().to_string(index=False))
    else:
        features(sys.argv[2] if len(sys.argv) > 2 else "dev")

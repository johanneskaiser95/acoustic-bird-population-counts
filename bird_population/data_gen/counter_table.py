#!/usr/bin/env python3
"""WP-F-04 / WP-A-04 part 2: clip MAE of the counters by model and vocoder, pure and 1:1 with real calls, against the archived real and cfm_g2
counters (same recipe, same test calls: data/data_gen/downstream). One generator seed feeds one counter seed, so the SD holds both.

    $PY counter_table.py [--runs work/counter/runs] [--out results/wp_f/WP-F-04]   -> counter_runs.csv, counter_summary.csv, counter_contrasts.csv
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import config as C

ARCHIVE = C.INPUT / "downstream"
METRICS = ["mae_xc", "mae_inat", "ratio_xc", "ratio_inat", "corr_xc", "corr_inat", "val_mse", "epochs"]


def load(folder: Path) -> pd.DataFrame:
    return pd.DataFrame([json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))])


def parse(source: str) -> dict:
    mix = source.startswith("real+")
    v = source.removeprefix("real+")
    if "." not in v:
        return dict(mix=mix, model=v, gen_seed=np.nan, vocoder="")
    name, voc = v.split(".")
    arm, s, g = name.split("_")
    return dict(mix=mix, model=f"{arm}_{g}", gen_seed=int(s[1:]), vocoder=voc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=C.WORK / "counter/runs")
    ap.add_argument("--out", type=Path, default=C.RESULTS / "wp_f/WP-F-04")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    new = load(a.runs)
    old = load(ARCHIVE)
    old = old[old.source.isin(["real", "cfm_g2", "real+cfm_g2"]) & old.species.isin(new.species.unique())]
    d = pd.concat([new.assign(origin="wp_f04"), old.assign(origin="archive")], ignore_index=True)
    d = pd.concat([d, pd.DataFrame([parse(s) for s in d.source], index=d.index)], axis=1)
    d.round(4).to_csv(a.out / "counter_runs.csv", index=False)
    keys = ["species", "mix", "model", "vocoder", "origin"]
    m = [x for x in METRICS if x in d]
    s = d.groupby(keys)[m].agg(["mean", "std"]).round(3)
    s.columns = [f"{x}_{y}" for x, y in s.columns]
    s["seeds"] = d.groupby(keys).size()
    s.reset_index().to_csv(a.out / "counter_summary.csv", index=False)
    rows = []                                   # typical vs varied, per vocoder; vocoder per model: paired by seed
    n = d[d.origin == "wp_f04"]
    for (sp, mix), g in n.groupby(["species", "mix"]):
        p = g.pivot_table(index=["model", "vocoder"], columns="seed", values="mae_xc")
        for voc in g.vocoder.unique():
            for one, other in (("full_g1", "multi_g2"), ("multibudget_g1", "full_g1"), ("multibudget_g1", "multi_g2")):
                if (one, voc) in p.index and (other, voc) in p.index:
                    x = p.loc[(one, voc)] - p.loc[(other, voc)]
                    rows.append(dict(species=sp, mix=mix, contrast=f"{one} - {other} @ {voc}", mean=x.mean(), sd=x.std(), better_seeds=int((x < 0).sum()), seeds=int(x.notna().sum())))
        for model in g.model.unique():
            if (model, "gl64") in p.index and (model, "bigvganft") in p.index:
                x = p.loc[(model, "bigvganft")] - p.loc[(model, "gl64")]
                rows.append(dict(species=sp, mix=mix, contrast=f"bigvganft - gl64 @ {model}", mean=x.mean(), sd=x.std(), better_seeds=int((x < 0).sum()), seeds=int(x.notna().sum())))
    t = pd.DataFrame(rows).round(3)
    t.to_csv(a.out / "counter_contrasts.csv", index=False)
    print(s[["mae_xc_mean", "mae_xc_std", "seeds"]].to_string())
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()

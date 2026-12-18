#!/usr/bin/env python3
"""Stage 2 · aviary feature: the stage-1 clips of one run reduced to one number per aviary (switches tail, days, plain).

    signal   ibis without `plain`: bout starts (-> bout rate) · otherwise the clip value
    mean     ARIA: sum(signal) / hours, i.e. CWR resp. bout rate exactly as feature_builder · CRNN: mean per clip
    tail     TAIL[species] over the clips; ARIA clips as rate per hour (signal / duration) so short clips weigh alike
    days     the statistic per recording day, then the mean over days
    flock    flamingo without `plain`: x (1 + flock_index * occupancy^2), both read from the baseline's features
             (the index needs scikit-maad on up to 4500 segments; not recomputed)
CRNN: per seed, then the median over seeds (as new_approach/select.py).

    $PY s2_aviary.py <run>          -> runs/<run>/02_aviary/<species>.csv
"""
from __future__ import annotations
import argparse
import numpy as np, pandas as pd
import config as C
import s1_clips as S1

TAILF = {"p99": lambda x: float(np.percentile(x, 99)),
         "top1pct": lambda x: float(np.sort(x)[-max(1, len(x) // 100):].mean())}


def baseline_features() -> pd.DataFrame:
    f = pd.concat([pd.read_csv(C.BASE / "features/stage2_features_aria.csv"),
                   pd.read_csv(C.BASE / "features/stage2_features_eval.csv")])
    return f.set_index(["aviary", "species"])


def statistic(d: pd.DataFrame, sp: str, source: str, tail: bool) -> float:
    if not tail:
        return float(d.signal.sum() / d.dur_s.sum() * 3600) if source == "aria" else float(d.signal.mean())
    x = (d.signal / d.dur_s * 3600).to_numpy() if source == "aria" else d.signal.to_numpy()
    return TAILF[C.TAIL[sp]](x)


def aviary_value(d: pd.DataFrame, sp: str, source: str, on: tuple) -> float:
    if "days" in on:
        return float(np.mean([statistic(g, sp, source, "tail" in on) for _, g in d.groupby("day")]))
    return statistic(d, sp, source, "tail" in on)


def build(run: str) -> None:
    on = C.parse(run)
    source = "crnn" if "crnn" in on else "aria"
    out = C.RUNS / run / "02_aviary"
    out.mkdir(parents=True, exist_ok=True)
    feats = baseline_features()
    for sp, full in C.SPECIES.items():
        rows = []
        for av in C.aviaries(sp):
            d = S1.load(source, sp, av)
            d["signal"] = d.bout_start.astype(float) if sp == "ibis" and "plain" not in on else d.value
            per_seed = {s: aviary_value(g, sp, source, on) for s, g in d.groupby("seed")}
            stat = float(np.median(list(per_seed.values())))
            b = feats.loc[(av, full)]
            flock = 1.0 + b.flock_index * b.positive_audio_fraction ** 2 if sp == "flamingo" and "plain" not in on else 1.0
            rows.append(dict(aviary=av, split=av.split("_")[0], true_count=(C.DEV[sp] | C.EVAL[sp])[av], statistic=stat,
                             flock_factor=flock, feature=stat * flock,
                             **{f"seed{s}": v for s, v in per_seed.items() if s >= 0}))
        pd.DataFrame(rows).to_csv(out / f"{sp}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="'baseline' or switches joined by '+', e.g. crnn+tail+plain")
    build(C.name(C.parse(ap.parse_args().run)))

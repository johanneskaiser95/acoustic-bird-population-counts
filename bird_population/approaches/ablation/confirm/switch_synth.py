#!/usr/bin/env python3
"""WP-A-04 part 1: a fifth switch `synth`: which G-10 counters feed the ablation (A real, B half generated, C only generated). Nothing is
trained. Stages 1-4 unchanged, config pointed at the arm's counters as in approaches/mix/synthaug_new/evaluate.py. Without `crnn` the arm has
no effect, so these 8 cells are the same in all arms.

    $PY confirm/switch_synth.py   -> results/synth_factorial.csv (species, arm, run, dev_mae, eval_mae; system = seeds 0-2)
                                     results/synth_seeds.csv (the same per single seed), synth_interactions.csv, synth_seed_spread.csv
"""
from __future__ import annotations
import argparse, shutil
from contextlib import contextmanager
from pathlib import Path
import pandas as pd
from common import C, RES, SYNTHAUG
import run as R  # noqa: E402

VIEWS = SYNTHAUG / "views"
WORK = (RES if RES != C.RESULTS else C.ROOT / "data/ablation_confirm") / "switch_synth"
ARMS = ("A", "B", "C")
ARIA_SHARED = C.SHARED / "clips_aria"
ALL_SPECIES = dict(C.SPECIES)
ALL_MODELS, ALL_RUNS, ALL_SHARED = C.MODELS, C.RUNS, C.SHARED


@contextmanager
def pointed(sp: str, models: Path, seeds: tuple, work: Path):
    C.MODELS, C.SEEDS, C.SPECIES, C.RUNS, C.SHARED = Path(models), seeds, {sp: ALL_SPECIES[sp]}, work, work / "_shared"
    (work / "_shared").mkdir(parents=True, exist_ok=True)
    link = work / "_shared/clips_aria"
    if not link.exists():
        link.symlink_to(ARIA_SHARED)      # the arms only differ in the CRNN table
    try:
        yield
    finally:
        C.MODELS, C.SEEDS, C.SPECIES, C.RUNS, C.SHARED = ALL_MODELS, (0, 1, 2), ALL_SPECIES, ALL_RUNS, ALL_SHARED


def cells(sp: str, arm: str, seeds: tuple, ons) -> list[dict]:
    work = WORK / arm / sp / "_".join(map(str, seeds))
    shutil.rmtree(work, ignore_errors=True)
    rows = []
    with pointed(sp, VIEWS / arm, seeds, work):
        for on in ons:
            m = R.run(on)
            p = pd.read_csv(work / C.name(on) / "predictions.csv").query("species == @sp")
            rows.append(dict(species=sp, arm=arm, seeds=" ".join(map(str, seeds)), run=C.name(on), crnn=int("crnn" in on), tail=int("tail" in on), days=int("days" in on), plain=int("plain" in on),
                             dev_mae=m[f"dev_mae_{sp}"], eval_mae=m[f"eval_mae_{sp}"], **{f"pred_{r.aviary}": r.predicted_count for r in p.itertuples()}))
    shutil.rmtree(work / "_shared/clips_crnn", ignore_errors=True)
    return rows


def seeds_of(sp: str, arm: str) -> list[int]:
    return sorted(int(d.name.split("seed")[1]) for d in (SYNTHAUG / "models").glob(f"{sp}_{arm}_seed*"))


def interactions(f: pd.DataFrame) -> pd.DataFrame:
    """effect of arm X over A with the other switch on, minus with it off (mean over the remaining switches), on the 8 CRNN cells"""
    rows = []
    g = f[f.crnn == 1]
    for (sp, metric), h in g.melt(id_vars=["species", "arm", "run", "tail", "days", "plain"], value_vars=["dev_mae", "eval_mae"], var_name="metric").groupby(["species", "metric"]):
        for arm in ("B", "C"):
            for sw in ("tail", "plain", "days"):
                eff = lambda v: h[(h.arm == arm) & (h[sw] == v)].value.mean() - h[(h.arm == "A") & (h[sw] == v)].value.mean()
                rows.append(dict(species=sp, metric=metric, arm=arm, switch=sw, effect_with=eff(1), effect_without=eff(0), interaction=eff(1) - eff(0)))
    return pd.DataFrame(rows).round(3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--species", nargs="+", default=list(ALL_SPECIES))
    ap.add_argument("--max-seeds", type=int, default=99, help="smoke test")
    a = ap.parse_args()
    fac = [on for on in C.factorial()]
    crnn_on = [on for on in fac if "crnn" in on]
    aria_on = [on for on in fac if "crnn" not in on]
    system, single = [], []
    for sp in a.species:
        base = cells(sp, "A", (0, 1, 2), aria_on)
        for arm in ARMS:
            system += [{**r, "arm": arm} for r in base] + cells(sp, arm, (0, 1, 2), crnn_on)
            for s in seeds_of(sp, arm)[:a.max_seeds]:
                single += cells(sp, arm, (s,), crnn_on)
                print(f"  {sp} {arm} seed {s}", flush=True)
    f, s = pd.DataFrame(system), pd.DataFrame(single)
    f.round(3).to_csv(RES / "synth_factorial.csv", index=False)
    s.round(3).to_csv(RES / "synth_seeds.csv", index=False)
    i = interactions(f)
    i.to_csv(RES / "synth_interactions.csv", index=False)
    pred = [c for c in s if c.startswith("pred_")]
    long = s.melt(id_vars=["species", "arm", "seeds", "run"], value_vars=pred, var_name="aviary", value_name="pred").dropna(subset=["pred"])
    sd = long.groupby(["species", "run", "arm", "aviary"]).pred.agg(["std", "count"]).reset_index().rename(columns={"std": "sd_pred", "count": "seeds"})
    sd["aviary"] = sd.aviary.str.removeprefix("pred_")
    sd.round(3).to_csv(RES / "synth_seed_spread.csv", index=False)
    print(f.pivot_table(index=["species", "run"], columns="arm", values="eval_mae").round(2).to_string())
    print(i.to_string(index=False))


if __name__ == "__main__":
    main()

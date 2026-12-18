#!/usr/bin/env python3
"""Runs configurations through stages 1-4 and collects them in results/factorial.csv.

Every run gets runs/<run>/: config.json, 01_clips (link to the shared stage-1 table of its source), 02_aviary/,
03_estimate/, predictions.csv, metrics.json. Stage 1 is built once per source; stages 2-4 are cheap and always rerun.

    $PY run.py --all                    all 16 combinations of crnn, tail, days, plain
    $PY run.py crnn+tail plain ...      single runs ('baseline' = no switch)
"""
from __future__ import annotations
import argparse, json, os
import pandas as pd
import config as C
import s1_clips, s2_aviary, s3_estimate, s4_score


def run(on: tuple) -> dict:
    name, source = C.name(on), "crnn" if "crnn" in on else "aria"
    s1_clips.build(source)
    d = C.RUNS / name
    d.mkdir(parents=True, exist_ok=True)
    link = d / "01_clips"
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(os.path.relpath(C.SHARED / f"clips_{source}", d))
    (d / "config.json").write_text(json.dumps({"run": name, "switches": {s: s in on for s in C.SWITCHES},
                                               "clip_source": source, "tail": C.TAIL, "seeds": list(C.SEEDS)}, indent=1))
    s2_aviary.build(name)
    s3_estimate.build(name)
    return s4_score.build(name)


def collect() -> pd.DataFrame:
    """results/factorial.csv: one row per run and species"""
    rows = []
    for m in sorted(C.RUNS.glob("*/metrics.json")):
        r = json.loads(m.read_text())
        p = pd.read_csv(m.parent / "predictions.csv")
        for sp in C.SPECIES:
            e = p[(p.species == sp) & (p.split == "eval")].set_index("aviary").predicted_count
            rows.append(dict(run=r["run"], species=sp, **{s: int(s in r["switches"]) for s in C.SWITCHES},
                             reference=int(set(r["switches"]) == set(C.REFERENCE[sp])), dev_mae=r[f"dev_mae_{sp}"],
                             eval_mae=r[f"eval_mae_{sp}"], eval_pred=" / ".join(str(int(v)) for v in e.values)))
    f = pd.DataFrame(rows)
    C.RESULTS.mkdir(exist_ok=True)
    f.to_csv(C.RESULTS / "factorial.csv", index=False)
    return f


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    todo = C.factorial() if a.all else [C.parse(r) for r in a.runs]
    for on in todo:
        m = run(on)
        print(f"{C.name(on):26s} eval {m['eval_mae']:6.2f} · " + " · ".join(
            f"{sp} dev {m[f'dev_mae_{sp}']:6.2f} eval {m[f'eval_mae_{sp}']:6.2f}" for sp in C.SPECIES), flush=True)
    f = collect()
    ref = f[f.reference == 1].set_index("species")
    print(f"\nreference (new_approach) per species: " + ", ".join(f"{sp} {ref.run[sp]} eval {ref.eval_mae[sp]:.2f}"
                                                          for sp in ref.index if sp in ref.index)
          + f" -> eval MAE {ref.eval_mae.mean():.2f}" if len(ref) == len(C.SPECIES) else "")

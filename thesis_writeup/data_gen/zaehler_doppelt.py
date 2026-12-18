#!/usr/bin/env python3
"""Zähler mit doppelt so vielen Trainingsclips: E (zusätzliche Clips mit erzeugten Rufen), A2 (dieselben mit echten).

Warum so: Variante D verdoppelt nur den Rufpool. Hier wächst der Trainingssatz selbst, von 7.650 auf 15.300 Clips: die
7.650 Clips aus A unverändert, dazu 7.650 neu gezogene Szenen (Hintergrund, Störrufe, Pegel, Zeiten, Rufauswahl).
A2 ist die Kontrolle und nur nötig, falls E besser ist als A: Sie trennt „mehr Clips“ von „erzeugte Rufe“. Beide Pools haben
dieselbe Reihenfolge, deshalb sind die neuen Szenen in A2 und E bis auf die Rufe gleich.
Aufteilung nach Aufnahmen und Validierungsclips wie in A. Zwillinge: multi_conv, g = 1, Seed 0 (Runde 2).

Regel, vor dem ersten Training festgelegt: E ist besser als A, wenn das 95-%-Intervall der gepaarten Differenz auf eval
ohne Flock-Faktor (das Maß der Arbeit) ganz unter Null liegt. Dev und „mit Flock-Faktor“ werden nur berichtet.

    $PY data_gen/zaehler_doppelt.py build <E|A2>           [CPU]
    $PY data_gen/zaehler_doppelt.py train <E|A2> <seed>    [GPU]
    $PY data_gen/zaehler_doppelt.py infer <E|A2>           [GPU]
    $PY data_gen/zaehler_doppelt.py score                   -> results/zaehler/doppelt_{runs,vergleich}.csv
"""
import json, random, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zaehler_tangoflux as Z
import zaehler_variante_d as D

V, SP, SEEDS, SCENE_SEED = "doppelt", Z.SP, Z.SEEDS, 1                 # Szenen von A: Seed 0
POOL = {"E": Z.OLD / "data/mix/synthaug_mb/pools/flamingo/C/calls.csv", "A2": Z.OLD / "data/mix/synthaug/pools/flamingo/A/calls.csv"}


def model_dir(arm: str, s: int) -> Path:
    return Z.WORK / V / "run/models" / f"{SP}_{arm}_seed{s}"


def build(arm: str) -> None:
    AR = Z.arms(V)
    import pools as P, build as B
    new = f"{arm}_neu"
    (AR.pool_dir(SP) / new).mkdir(parents=True, exist_ok=True)
    shutil.copy(POOL[arm], AR.pool_dir(SP) / new / "calls.csv")
    M = P.builder(SP)
    split, r0 = M.split_by_group, random.Random(M.SEED)                # Aufteilung train/val bleibt die von A, nur die Szenen sind neu
    M.split_by_group = lambda df, group, _rng: split(df, group, r0)
    M.SEED = SCENE_SEED
    B.build(SP, new)

    a, n, out, sfx = AR.clips_dir(SP, "A"), AR.clips_dir(SP, new), AR.clips_dir(SP, arm), AR.SPECIES[SP]["sfx"]
    assert json.loads((a / f"pools{sfx}.json").read_text()) == json.loads((n / f"pools{sfx}.json").read_text())
    la, ln = (pd.read_csv(x / f"labels{sfx}.csv") for x in (a, n))
    parts = [(a, la, "A"), (n, ln[ln.split == "train"], "neu")]        # val nur aus A
    for s in ("train", "val"):
        shutil.rmtree(out / f"{s}{sfx}", ignore_errors=True); (out / f"{s}{sfx}").mkdir(parents=True)
    rows = []
    for src, lab, tag in parts:
        for r in lab.to_dict("records"):
            p = Path(r["path"]); rel = p.parent / f"{tag}_{p.name}"
            (out / rel).symlink_to((src / p).resolve(strict=True))
            rows.append({**r, "path": str(rel)})
    lab = pd.DataFrame(rows)
    lab.to_csv(out / f"labels{sfx}.csv", index=False)
    tr = lab[lab.split == "train"]
    assert len(tr) == 2 * (la.split == "train").sum() and (tr["count"].value_counts() == 300).all() and (lab.split == "val").sum() == (la.split == "val").sum()
    half = len(tr) // 2
    same = float((tr.background.to_numpy()[:half] == tr.background.to_numpy()[half:]).mean())
    assert same < 0.01, same                                          # sonst wären es die Szenen aus A
    print(dict(arm=arm, train=len(tr), val=int((lab.split == "val").sum()), gleicher_hintergrund=same))


def train(arm: str, seed: int) -> None:
    Z.arms(V)
    import train as T
    print(T.train(SP, arm, seed))


def infer(arm: str) -> None:
    Z.arms(V)
    import infer as I
    sys.path.insert(0, str(Z.GVV)); import gvv
    dirs = {s: model_dir(arm, s) for s in SEEDS}
    assert all((d / "time.json").exists() for d in dirs.values()), "Training nicht fertig"
    for av in gvv.AVIARIES:
        todo = {s: d / "best.pt" for s, d in dirs.items() if not (d / f"clips_{av}.csv").exists()}
        for s, df in (I.run(todo, av) if todo else {}).items():
            df.to_csv(dirs[s] / f"clips_{av}.csv", index=False)
        print(arm, av, flush=True)


def score() -> None:
    import os
    os.chdir(Z.OLD); sys.path.insert(0, str(Z.GVV)); import gvv
    sides = {"A": lambda s: gvv.reference_dir("real_A", s), "B": lambda s: gvv.reference_dir("gl_B_k0", s),
             "C": lambda s: gvv.reference_dir("gl_C_k0", s), "D": D.model_dir,
             "E": lambda s: model_dir("E", s), "A2": lambda s: model_dir("A2", s)}
    rows = []
    for side, d in sides.items():
        if not all((d(s) / f"clips_{av}.csv").exists() for s in SEEDS for av in gvv.AVIARIES):
            print(side, "fehlt"); continue
        for s in SEEDS:
            for cell, fl in (("ohne", False), ("mit", True)):
                dev, ev = gvv.p99_mae(d(s), fl)
                rows.append(dict(side=side, seed=s, flock=cell, dev_mae=dev, eval_mae=ev))
    runs = pd.DataFrame(rows)
    runs.to_csv(Z.RES / "doppelt_runs.csv", index=False)
    m = runs.groupby(["side", "flock"], sort=False)[["dev_mae", "eval_mae"]].mean()
    assert np.allclose(m.loc[("A", "ohne")], (23.00, 27.20)), m
    w = runs.set_index(["side", "flock", "seed"])
    cmp = []
    for x, ref in (("E", "A"), ("E", "D"), ("E", "A2"), ("A2", "A")):
        if not {x, ref} <= set(runs.side):
            continue
        for fl in ("ohne", "mit"):
            for col in ("dev_mae", "eval_mae"):
                diff = (w.loc[(x, fl), col] - w.loc[(ref, fl), col]).to_numpy()
                half = gvv.T9 * diff.std(ddof=1) / np.sqrt(len(diff))      # gepaart über die 10 Zähler-Seeds
                cmp.append(dict(side=x, gegen=ref, flock=fl, mass=col, delta=diff.mean(), ci_low=diff.mean() - half,
                                ci_high=diff.mean() + half, besser=int((diff < 0).sum()), schlechter=int((diff > 0).sum())))
    pd.DataFrame(cmp).to_csv(Z.RES / "doppelt_vergleich.csv", index=False)
    print(m.round(2).to_string()); print(pd.DataFrame(cmp).round(2).to_string())


if __name__ == "__main__":
    step, *a = sys.argv[1:]
    {"build": lambda: build(a[0]), "train": lambda: train(a[0], int(a[1])), "infer": lambda: infer(a[0]), "score": score}[step]()

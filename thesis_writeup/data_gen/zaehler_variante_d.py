#!/usr/bin/env python3
"""Variante D des Zählertrainings: zu den echten Rufen kommen ihre Zwillinge hinzu (Pool 4.346 echt + 4.346 erzeugt).

Warum so: A, B und C halten die Zahl der Rufe gleich und fragen, ob erzeugte Rufe echte ersetzen können. D fragt, ob
sie zusätzlich helfen. Die Zahl der Trainingsclips bleibt bei 7.650, damit nur der Pool wechselt und nicht der
Trainingsumfang. Zwillinge: multi_conv, g = 1, Seed 0 (Runde 2, liegen vor). Kette und Auswertung wie
zaehler_tangoflux.py: derselbe Builder, dieselben 10 Zähler-Seeds, p99 je Voliere, Rate aus dev.

Zwei Abweichungen von B und C, beide erzwungen durch den größeren Pool:
- Der Builder zieht aus einer doppelt so langen Liste, sein Zufallsstrom läuft anders. Die Trainingsclips sind
  deshalb nicht clipweise mit A gepaart (andere Hintergründe, Pegel, Einsätze); gepaart ist nur über die Zähler-Seeds.
- Die Validierungsclips werden aus Arm A übernommen, damit Early Stopping alle Varianten auf denselben echten Clips
  beurteilt.

    $PY data_gen/zaehler_variante_d.py build            Pool + Clip-Set [CPU]
    $PY data_gen/zaehler_variante_d.py train <seed>     [GPU]
    $PY data_gen/zaehler_variante_d.py infer            Clip-Zählungen, 6 Volieren [GPU]
    $PY data_gen/zaehler_variante_d.py score   -> results/zaehler/variante_d_{runs,vergleich}.csv, tabellen/zaehler_variante_d.tex
"""
import json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zaehler_tangoflux as Z

V, ARM, SP, SEEDS = "variante_d", "D", Z.SP, Z.SEEDS


def model_dir(s: int) -> Path:
    return Z.WORK / V / "run/models" / f"{SP}_{ARM}_seed{s}"


def build() -> None:
    AR = Z.arms(V)
    import pools as P, build as B
    c = pd.read_csv(Z.CONDITIONS)
    assert all(Path(p).exists() for p in c.gen), "Zwillinge aus Runde 2 fehlen"
    d = P.original(SP)
    twins = d.iloc[c.row.to_numpy()].assign(path=c.gen.to_numpy(), source="generated")   # Aufnahme-ID des echten Rufs: bleibt im Trainingsteil
    pool = pd.concat([d.assign(source="real"), twins], ignore_index=True)
    (AR.pool_dir(SP) / ARM).mkdir(parents=True, exist_ok=True)
    pool.to_csv(AR.pool_dir(SP) / ARM / "calls.csv", index=False)
    B.build(SP, ARM)

    a, dd, sfx = AR.clips_dir(SP, "A"), AR.clips_dir(SP, ARM), AR.SPECIES[SP]["sfx"]
    pa, pd_ = (json.loads((x / f"pools{sfx}.json").read_text()) for x in (a, dd))
    assert pd_ == {**pa, "train_calls": 2 * pa["train_calls"]}, (pa, pd_)        # nur der Rufpool wächst, Split wie in A
    la, ld = pd.read_csv(a / f"labels{sfx}.csv"), pd.read_csv(dd / f"labels{sfx}.csv")
    assert len(la) == len(ld) and (la[["split", "path", "count"]].to_numpy() == ld[["split", "path", "count"]].to_numpy()).all()
    shutil.rmtree(dd / f"val{sfx}"); shutil.copytree(a / f"val{sfx}", dd / f"val{sfx}")
    ld[ld.split == "val"] = la[la.split == "val"]
    ld.to_csv(dd / f"labels{sfx}.csv", index=False)
    print(dict(clips=len(ld), pool=pd_, val="aus Arm A"))


def train(seed: int) -> None:
    Z.arms(V)
    import train as T
    print(T.train(SP, ARM, seed))


def infer() -> None:
    Z.arms(V)
    import infer as I
    sys.path.insert(0, str(Z.GVV)); import gvv
    dirs = {s: model_dir(s) for s in SEEDS}
    assert all((d / "time.json").exists() for d in dirs.values()), "Training nicht fertig"
    for av in gvv.AVIARIES:
        todo = {s: d / "best.pt" for s, d in dirs.items() if not (d / f"clips_{av}.csv").exists()}
        for s, df in (I.run(todo, av) if todo else {}).items():
            df.to_csv(dirs[s] / f"clips_{av}.csv", index=False)
        print(av, flush=True)


def score() -> None:
    import os
    os.chdir(Z.OLD); sys.path.insert(0, str(Z.GVV)); import gvv
    sides = {"A, echt": lambda s: gvv.reference_dir("real_A", s),
             "B, zur Hälfte erzeugt": lambda s: gvv.reference_dir("gl_B_k0", s),
             "C, ganz erzeugt": lambda s: gvv.reference_dir("gl_C_k0", s),
             "D, echt und erzeugt": model_dir}
    rows = []
    for side, d in sides.items():
        for s in SEEDS:
            if all((d(s) / f"clips_{av}.csv").exists() for av in gvv.AVIARIES):
                for cell, fl in (("ohne", False), ("mit", True)):
                    dev, ev = gvv.p99_mae(d(s), fl)
                    rows.append(dict(side=side, seed=s, flock=cell, dev_mae=dev, eval_mae=ev))
    runs = pd.DataFrame(rows)
    runs.to_csv(Z.RES / "variante_d_runs.csv", index=False)
    m = runs.groupby(["side", "flock"], sort=False)[["dev_mae", "eval_mae"]].mean().unstack("flock")
    ref = "A, echt"
    assert abs(m.loc[ref, ("dev_mae", "ohne")] - 23.00) < 0.006 and abs(m.loc[ref, ("eval_mae", "ohne")] - 27.20) < 0.006, m.loc[ref]
    de = lambda x: f"{x:.2f}".replace(".", ",")
    body, cmp = [], []
    for side in m.index:
        delta = "--"
        for fl in ("ohne", "mit"):
            for col in ("dev_mae", "eval_mae"):
                x = runs[(runs.side == ref) & (runs.flock == fl)].set_index("seed")[col]
                y = runs[(runs.side == side) & (runs.flock == fl)].set_index("seed")[col]
                diff = (y - x).dropna().to_numpy()
                if side == ref or len(diff) != 10:
                    continue
                half = gvv.T9 * diff.std(ddof=1) / np.sqrt(10)                # gepaart über die 10 Zähler-Seeds
                cmp.append(dict(side=side, gegen=ref, flock=fl, mass=col, delta=diff.mean(), ci_low=diff.mean() - half,
                                ci_high=diff.mean() + half, schlechter=int((diff > 0).sum()), besser=int((diff < 0).sum())))
                if (fl, col) == ("ohne", "eval_mae"):
                    delta = f"${'+' if diff.mean() >= 0 else '-'}{de(abs(diff.mean()))}$ [{de(diff.mean() - half)}; {de(diff.mean() + half)}]"
        r, n = m.loc[side], runs[(runs.side == side) & (runs.flock == "ohne")].seed.nunique()
        body.append(f"{side} & {n} & {de(r['dev_mae', 'ohne'])} / {de(r['eval_mae', 'ohne'])} & {de(r['dev_mae', 'mit'])} / {de(r['eval_mae', 'mit'])} & {delta} \\\\")
    pd.DataFrame(cmp).to_csv(Z.RES / "variante_d_vergleich.csv", index=False)
    (Z.HERE.parent / "writings/results/tabellen/zaehler_variante_d.tex").write_text("\n".join(body) + "\n")
    print("\n".join(body)); print(pd.DataFrame(cmp).round(2).to_string())


if __name__ == "__main__":
    step, *a = sys.argv[1:]
    {"build": build, "train": lambda: train(int(a[0])), "infer": infer, "score": score}[step]()

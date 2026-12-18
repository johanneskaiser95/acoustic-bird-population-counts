"""Flamingo: Fehler des vorgeschlagenen Systems, wenn nur die Zusammenfassung der Rufzahlen wechselt.

Warum: Belegt die Wahl des 99-%-Quantils (Abschnitt Vorgehen). Zähler und Schätzer bleiben wie im vorgeschlagenen
System (bird_population/approaches/new_approach/select.py: Median über Seeds, Rate pro Tier, dev leave-one-out).
Die Rufzahlen je Clip (24 MB) bleiben im alten Repo; hierher kommt nur die Zusammenfassung je Voliere und Seed
(zusammenfassung_flamingo.csv). Fehlt das alte Repo, wird die Tabelle aus dieser CSV gebaut.
    python approaches/tabelle_zusammenfassung.py  ->  writings/results/tabellen/zusammenfassung_flamingo.tex
"""
import csv
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
CLIPS = Path("/home/johannes/projects/bird_population/approaches/new_approach/models")
CSV = ROOT / "approaches/zusammenfassung_flamingo.csv"
OUT = ROOT / "writings/results/tabellen/zusammenfassung_flamingo.tex"
DEV = {"dev_aviary_2": 107, "dev_aviary_4": 161, "dev_aviary_5": 52, "dev_aviary_6": 52}
EVAL = {"eval_aviary_4": 11, "eval_aviary_8": 195}
SEEDS = (0, 1, 2)
STATS = {"median": "Median", "mittel": "Mittel", "p90": "90-\\%-Quantil",
         "p99": "99-\\%-Quantil (vorgeschlagenes System)"}


def de(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


if CLIPS.exists():
    import numpy as np
    import pandas as pd
    with open(CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["voliere", "bestand", "seed", *STATS])
        for a, n in {**DEV, **EVAL}.items():
            for s in SEEDS:
                c = pd.read_csv(CLIPS / f"flamingo_seed{s}" / f"clips_{a}.csv")["count"].values
                w.writerow([a, n, s, *(f"{v:.6f}" for v in (np.median(c), c.mean(), np.percentile(c, 90),
                                                               np.percentile(c, 99)))])

data = list(csv.DictReader(open(CSV)))
rows = []
for key, name in STATS.items():
    val = {a: median(float(r[key]) for r in data if r["voliere"] == a) for a in {**DEV, **EVAL}}
    rate = {a: val[a] / DEV[a] for a in DEV}
    dev = mean(abs(max(round(val[h] / mean(rate[a] for a in DEV if a != h)), 0) - DEV[h]) for h in DEV)
    r_all = mean(rate.values())
    ev = mean(abs(max(round(val[a] / r_all), 0) - EVAL[a]) for a in EVAL)
    rows.append(f"{name} & {de(dev)} & {de(ev)} & {de(max(rate.values()) / min(rate.values()))} \\\\")
OUT.write_text("\n".join(rows) + "\n")
print("\n".join(rows))

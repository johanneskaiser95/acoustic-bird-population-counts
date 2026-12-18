"""Baut die 18-zeilige Ablationstabelle (16 Zellen + berichtete Werte von Rang 1 und Rang 2) als LaTeX.

Warum: Die Zellen kommen direkt aus factorial.csv, damit Tabelle und Datei nicht auseinanderlaufen.
Die Zeilen von Rang 1 und 2 sind berichtete Werte (dev: Paper der Autoren, eval: Challenge-Ergebnisse) und
stehen deshalb hier im Skript, nicht in der CSV.
    python approaches/tabelle_ablation.py  ->  writings/results/tabellen/ablation.tex
"""
import csv
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/ergebnisse/bird_population/approaches/ablation/results/factorial.csv"
OUT = ROOT / "writings/results/tabellen/ablation.tex"
SW, SPECIES = ("crnn", "tail", "days", "plain"), ("flamingo", "quelea", "ibis")
REPORTED = {"Rang~1 (berichtet)": (1.50, 20.00, 0.00, 4.50, 0.00, 3.00),
            "Rang~2 (berichtet)": (4.50, 23.50, 0.00, 6.00, 0.00, 10.50)}
PROPOSED = {"flamingo": ("crnn", "tail", "plain"), "quelea": (), "ibis": SW}   # Zellen des vorgeschlagenen Systems


def de(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


cells = {}
for r in csv.DictReader(open(SRC)):
    on = tuple(s for s in SW if r[s] == "1")
    cells[on, r["species"]] = (float(r["dev_mae"]), float(r["eval_mae"]))
BEST = {sp: tuple(min(v[i] for (_, s2), v in cells.items() if s2 == sp) for i in (0, 1)) for sp in SPECIES}
rows = []
for n in range(5):
    for on in combinations(SW, n):
        vals = []
        for sp in SPECIES:
            d, e = cells[on, sp]
            for i, v in enumerate((d, e)):
                t = f"\\underline{{{de(v)}}}" if v == BEST[sp][i] else de(v)   # kleinster Wert der Spalte
                vals.append(f"\\textbf{{{t}}}" if PROPOSED[sp] == on else t)
        name = "keiner (Baseline)" if not on else "\\texttt{" + "+".join(on) + "}"
        rows.append(f"{len(rows) + 1} & {name} & " + " & ".join(vals) + r" \\")
rows.append(r"\midrule")
for i, (name, v) in enumerate(REPORTED.items()):
    rows.append(f"{17 + i} & {name} & " + " & ".join(de(x) for x in v) + r" \\")
OUT.write_text("\n".join(rows) + "\n")
print("wrote", OUT, len(cells) // 3, "Zellen")

"""Fehlertabelle des Anhangs "Weitere Ansätze zur Bestandsschätzung".

Warum: Die Werte kommen aus der einheitlichen Auswertung des alten Repos (compare_all.csv), damit alle Ansätze gleich
gewertet sind. Stimm-Identität zählt nur den Ibis; ihr dev-Wert ist das Mittel über drei Encoder-Seeds aus
value_check.csv, eval wurde nur mit Seed 1 gezählt.
    python approaches/tabelle_weitere_ansaetze.py  ->  writings/results/tabellen/weitere_ansaetze.tex
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/ergebnisse/bird_population/approaches/scripts_tmp_results"
OUT = ROOT / "writings/results/tabellen/weitere_ansaetze.tex"
ROWS = [("Räumliche Quellenzählung", "custom_5", "main"), ("Inventar als Negativ-Information", "custom_8", "target_legal"),
        ("Kurvenform aus Simulation", "custom_7", "main"), ("Artübergreifende Kalibrierung", "custom_3", "C-b-G"),
        None, ("N-Mixture-Modell", "custom_4", "M3"), "mid",
        ("Baseline", "baseline", "main"), ("Vorgeschlagenes System", "new_approach", "select")]


def de(x) -> str:
    return f"{float(x):.2f}".replace(".", ",")


cmp = {(r["approach"], r["variant"]): r for r in csv.DictReader(open(SRC / "compare_all.csv")) if not r["seed"]}
ibis = next(r for r in csv.DictReader(open(SRC / "value_check.csv"))
            if r["approach"] == "custom_1" and r["species"] == "Hadada ibis")
lines = []
for row in ROWS:
    if row is None:
        lines.append(f"Stimm-Identität (nur Ibis) & {de(ibis['dev_main'])} & {de(ibis['eval_main'])} \\\\")
        continue
    if row == "mid":
        lines.append(r"\midrule")
        continue
    r = cmp[row[1], row[2]]
    lines.append(f"{row[0]} & {de(r['dev_loo_mae'])} & {de(r['eval_mae'])} \\\\")
OUT.write_text("\n".join(lines) + "\n")
print("\n".join(lines))

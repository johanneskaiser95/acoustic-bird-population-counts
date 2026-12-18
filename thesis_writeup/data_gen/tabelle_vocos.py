"""Tabelle tab:ec-quality-vocos der Thesis: wie tab:ec-quality (Griffin-Lim), aber Audio aus Vocos.

Warum eigene Datei: Die Vocos-Läufe liegen in zwei Ablagen (alte Arme in data/ergebnisse, multi_conv aus WP-D-03 in
data_gen/results; one_each und multi_conv bei g = 2 aus WP-D-04).
    python data_gen/tabelle_vocos.py  ->  writings/results/tabellen/erkennung_vocos.tex
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DIRS = [ROOT / "data/ergebnisse/bird_population/data_gen/results", ROOT / "data_gen/results"]
det = pd.concat(pd.read_csv(d / "detector.csv") for d in DIRS).query("cond == 'aviary' and source == 'xc' and detector == 'aria'").drop_duplicates(["version", "species"])
met = pd.concat(pd.read_csv(d / "metrics.csv") for d in DIRS).query("source == 'xc'").drop_duplicates(["version", "species"])
ROWS = (("multi", 1, r"\texttt{multi\_species}"), ("multi", 2, r"\texttt{multi\_species}"), ("match", 2, r"\texttt{one\_each}"),
        ("full", 1, r"\texttt{one\_each\_conv}"), ("full", 2, r"\texttt{one\_each\_conv}"),
        ("multibudget", 1, r"\texttt{multi\_conv}"), ("multibudget", 2, r"\texttt{multi\_conv}"))


def de(x, d):
    return f"{x:.{d}f}".replace(".", ",")


def mean(df, versions, col):
    v = [df[df.version == x][col].mean() for x in versions]
    assert all(df[df.version == x].species.nunique() == 8 for x in versions), versions
    return sum(v) / len(v)


def row(label, g, versions):
    return f"{label} & {g} & {de(mean(det, versions, 'det_rate'), 3)} & {de(mean(met, versions, 'fd'), 2)} & {de(mean(met, versions, 'diversity'), 3)} \\\\"


if __name__ == "__main__":
    for arm, g, _ in ROWS[:5]:                                    # Gegenprobe: Griffin-Lim muss tab:ec-quality ergeben
        print(arm, g, row("GL", g, [f"{arm}_s{k}_g{g}" for k in range(3)]))
    rows = [r"echt, ohne Vocoder & -- & " + de(det[det.version == "real"].det_rate.mean(), 3) + r" & 0 & 1 \\",
            row("echt, durch Vocos", "--", ["copy+vocos"])]
    rows += [row(lab, g, [f"{arm}_s{k}_g{g}+vocos" for k in range(3)]) for arm, g, lab in ROWS]
    out = ROOT / "writings/results/tabellen/erkennung_vocos.tex"
    out.write_text("\n".join(rows) + "\n"); print(out.read_text())

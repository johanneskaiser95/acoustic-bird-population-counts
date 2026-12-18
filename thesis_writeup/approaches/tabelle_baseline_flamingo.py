"""Flamingo: Merkmal und Schätzung der Baseline je Voliere (Abschnitt Offizielle Baseline).

Warum: Zeigt je Voliere, dass das fCWR nicht mit dem Bestand wächst; daraus folgt der Fehler der Baseline.
Schätzer wie in der Baseline: Rate pro Tier, dev leave-one-out, eval mit der Rate aus allen dev-Volieren.
    python approaches/tabelle_baseline_flamingo.py  ->  writings/results/tabellen/baseline_flamingo.tex
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/ergebnisse/bird_sound_analysis/results/00_daten/dateien/approaches/baseline/features"
OUT = ROOT / "writings/results/tabellen/baseline_flamingo.tex"


def de(x: float, d: int) -> str:
    s = f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return s


d = pd.concat([pd.read_csv(SRC / "stage2_features_aria.csv"), pd.read_csv(SRC / "stage2_features_eval.csv")])
d = d[d.species == "Greater flamingo"].set_index("aviary")
n, cwr, f = d.ground_truth_count, d.confidence_weighted_rate, d.flock_corrected_cwr
rate = f / n
dev = [a for a in d.index if a.startswith("dev")]
est = {a: round(f[a] / rate[[b for b in dev if b != a]].mean()) if a in dev else round(f[a] / rate[dev].mean())
       for a in d.index}
rows = []
for a in d.index:
    if a.startswith("eval") and not any("midrule" in r for r in rows):
        rows.append(r"\midrule")
    rows.append(f"{a.replace('_aviary_', chr(92) + '_')} & {n[a]} & {de(cwr[a], 1)} & {de(f[a] / cwr[a], 2)} & "
                f"{de(f[a], 0)} & {de(rate[a], 1)} & {est[a]} \\\\")
OUT.write_text("\n".join(rows) + "\n")
print("\n".join(rows))
mae = lambda av: sum(abs(est[a] - n[a]) for a in av) / len(av)
print("Rate", round(rate[dev].mean(), 2), "MAE dev", mae(dev), "eval", mae([a for a in d.index if a not in dev]))

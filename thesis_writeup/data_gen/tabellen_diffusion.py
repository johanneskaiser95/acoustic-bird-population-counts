#!/usr/bin/env python3
"""Zwei Vergleichstabellen für Kap. 5: Generatoren ohne Training auf unseren Daten und auf unseren Daten trainierte.

Warum ein eigenes Skript: Die Zeilen kommen aus drei Läufen mit demselben Protokoll (alte Generatoren, Stable Audio 3
im alten Repo, DDPM und AudioLDM hier); hier werden sie gleich gemittelt: Xeno-canto-Testrufe, erst über die 8 Arten,
dann über die Generator-Seeds. Fehlt ein Lauf noch, bleibt seine Zeile weg.
    python data_gen/tabellen_diffusion.py -> writings/results/tabellen/diffusion_{ohne_training,trainiert}.tex
"""
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "data/ergebnisse/bird_population/data_gen/results"
NEW = ROOT / "data_gen/results"
OUT = ROOT / "writings/results/tabellen"
# (Beschriftung, Muster der Versionen); die Seeds stecken im Muster
OHNE = [("echte Rufe", r"real"), (r"\texttt{multi\_conv}, $g = 1$", r"multibudget_s\d_g1"),
        ("Stable Audio~3, a", r"t2a_a"), ("Stable Audio~3, b", r"t2a_b"), ("AudioLDM, a", r"audioldm_a"), ("AudioLDM, b", r"audioldm_b")]
MIT = [("echte Rufe", r"real"), (r"Flow Matching, $g = 1$", r"multibudget_s\d_g1"),
       (r"\quad Vocos", r"multibudget_s\d_g1\+vocos"), (r"\quad Vocos, weitertrainiert", r"multibudget_s\d_g1\+vocos2"),
       (r"\quad BigVGAN-v2", r"multibudget_s\d_g1\+bigvganft"),      # Vocoder statt Griffin-Lim (WP-D-03)
       (r"Flow Matching, $g = 2$", r"multibudget_s\d_g2"),
       ("DDPM, $g = 1$", r"multiddpm_s\d_g1"), ("DDPM, $g = 2$", r"multiddpm_s\d_g2")]


def load(name: str) -> pd.DataFrame:
    files = [OLD / name, OLD / "wp_f/WP-F-05_budget" / name, NEW / name]
    d = pd.concat([pd.read_csv(f) for f in files if f.exists()])
    return d[d.source == "xc"].drop_duplicates([c for c in ("detector", "cond", "version", "species") if c in d.columns], keep="last")


def de(x, n=2):
    return "--" if pd.isna(x) else f"{x:.{n}f}".replace(".", ",")


def rows(spec, det: pd.DataFrame, met: pd.DataFrame) -> tuple[list[str], dict]:
    rate = det.groupby(["version", "detector", "cond"]).det_rate.mean().unstack(["detector", "cond"])
    qual = met.groupby("version")[["fd", "diversity"]].mean()
    real = rate.loc["real"]
    out, seeds = [], {}
    for lab, pat in spec:
        vs = [v for v in rate.index if re.fullmatch(pat, v)]
        if not vs:
            continue
        r, q = rate.loc[vs].mean(), qual.reindex(vs).mean()
        seeds[lab] = len(vs)
        R = r["aria", "aviary"] / real["aria", "aviary"]
        fd = "--" if pat == "real" else de(q.fd)
        out.append(f"{lab} & {de(r['aria', 'clean'])} & {de(r['aria', 'aviary'])} & {de(r['birdnet', 'clean'])} & {de(r['birdnet', 'aviary'])} & {de(r['perch', 'clean'])} & {de(r['perch', 'aviary'])} & "
                   f"{de(R)} & {fd} & {de(q.diversity)} \\\\")
        if pat == "real":
            out.append(r"\midrule")
    return out, seeds


if __name__ == "__main__":
    det, met = load("detector.csv"), load("metrics.csv")
    for name, spec in (("ohne_training", OHNE), ("trainiert", MIT)):
        body, seeds = rows(spec, det, met)
        (OUT / f"diffusion_{name}.tex").write_text("\n".join(body) + "\n")
        print(name, seeds); print("\n".join(body))
    n = max((v for k, v in seeds.items() if k.startswith("DDPM")), default=0)
    (OUT / "ddpm_seeds.tex").write_text(f"{n} Seed{'s' if n != 1 else ''}\n")

#!/usr/bin/env python3
"""Check 2 (post hoc, 2026-11-29): detection rate of generated calls relative to real calls, next to the studies of
sec 3.3. Absolute rates are not comparable (classifier, classes, background, threshold differ); the ratio
generated / real under the same classifier is the closest thing. A rough comparison, not a test.

Own rates: ARIA on the Xeno-canto test calls, mean over 8 species (and 3 generator seeds), read from the old repo
(read-only): data_gen/results/wp_f/WP-F-05_budget/detector.csv (generators, real) and data_gen/results/detector.csv
(Stable Audio 3 = t2a_a scientific name, t2a_b common name). 'aviary' = on dev-aviary background (tab:ec-quality),
'clean' = on a noise floor 60 dB down (closer to the clean test conditions of the other studies).
det_rate = ARIA reports the species (as in sec:ec-judging); top1 = the species is ARIA's first choice.
Literature values were read in the PDFs (writings/literature/generative_models/), pages in the csv.

    .venv/bin/python experiments_2/check2_detection_literature/compare_rates.py
"""
from pathlib import Path
import pandas as pd

OLD = Path("/home/johannes/projects/bird_population/data_gen/results")
OUT = Path(__file__).resolve().parent / "results"


def own():
    d = pd.concat([pd.read_csv(OLD / "wp_f/WP-F-05_budget/detector.csv"), pd.read_csv(OLD / "detector.csv")])
    d = d[(d.detector == "aria") & (d.source == "xc")].drop_duplicates(["cond", "version", "species"])
    d["arm"] = d.version.str.replace(r"_s\d_", "_", regex=True)
    m = d.groupby(["arm", "cond"])[["det_rate", "top1"]].mean()
    rows = []
    for arm, label in (("multibudget_g1", "multi_conv, g = 1"), ("multi_g2", "multi_species, g = 2"),
                       ("t2a_a", "Stable Audio 3, wissenschaftlicher Name"), ("t2a_b", "Stable Audio 3, Trivialname")):
        for cond in ("aviary", "clean"):
            for metric in ("det_rate", "top1"):
                g, r = m.loc[(arm, cond), metric], m.loc[("real", cond), metric]
                rows.append(dict(study="diese Arbeit", generator=label, classifier="ARIA (BirdNET + Perch v2), vortrainiert",
                                 classes="offen (Tausende Arten)", chance="~0", condition=cond, decision=metric,
                                 rate_generated=round(g, 3), rate_real=round(r, 3), ratio=round(g / r, 2), source="WP-F-05_budget, detector.csv"))
    return rows


LIT = [
    dict(study="Song et al. 2026 (BirdDiff)", generator="BirdDiff", classifier="ResNet50, auf den eigenen echten Daten trainiert",
         classes="12 Kategorien (7 Arten, 5 Artgruppen), geschlossen", chance="0,083", condition="Testclips 2 s, Datensatz verrauscht",
         decision="Top-1-Accuracy", rate_generated=0.701, rate_real=">0,90 (Validierung und Test)", ratio="< 0,78",
         source="song2026_birddiff.pdf, PDF S. 3 (Datensatz), S. 10 (Klassifikator), S. 11 (Tab. 2)"),
    dict(study="Song et al. 2026", generator="DiffWave (Vergleich)", classifier="dieselbe ResNet50", classes="12, geschlossen",
         chance="0,083", condition="wie oben", decision="Top-1-Accuracy", rate_generated=0.359, rate_real=">0,90", ratio="< 0,40",
         source="song2026_birddiff.pdf, S. 1 (Abstract), S. 11"),
    dict(study="Deng et al. 2026", generator="TangoFlux, ohne Fine-Tuning", classifier="AVEX/BEATs, auf echtem Trainingsaudio feinjustiert, Köpfe je Art",
         classes="42 Lautanker über 6 Arten (~7 je Art), geschlossen", chance="~0,14", condition="Testset, einzelne Lautereignisse",
         decision="Makro-Accuracy über Anker", rate_generated=0.179, rate_real=0.885, ratio=0.20,
         source="deng2026_behavior_conditioned.pdf, S. 3 (Abschnitt 4.1), S. 4 (Tab. 2)"),
    dict(study="Deng et al. 2026", generator="TangoFlux, Fine-Tuning", classifier="wie oben", classes="wie oben", chance="~0,14",
         condition="wie oben", decision="Makro-Accuracy über Anker", rate_generated=0.599, rate_real=0.885, ratio=0.68, source="S. 4, Tab. 2"),
    dict(study="Deng et al. 2026", generator="TangoFlux Event-Aware, nur Zebrafink", classifier="wie oben", classes="Anker des Zebrafinken",
         chance="?", condition="wie oben", decision="Makro-Accuracy über Anker", rate_generated=0.758, rate_real=0.856, ratio=0.89,
         source="S. 4, Tab. 3"),
]

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    t = pd.DataFrame(own() + LIT)
    t.to_csv(OUT / "rates_vs_literature.csv", index=False)
    print(t[["study", "generator", "condition", "decision", "rate_generated", "rate_real", "ratio"]].to_string(index=False))

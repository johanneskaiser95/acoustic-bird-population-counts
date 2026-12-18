#!/usr/bin/env python3
"""Figure in sec:baseline (fig:m-baseline-pipeline): the three stages of the official baseline.

Taken over from bird_population/arbeiten/thesis/abbildungen/drawio/export/1_Baseline_pipeline_rank_4 (draw.io page
of the old repo) and the pages abb_06a/abb_06b/abb_07a. Changed: drawn with matplotlib in the style of
make_aria_detector.py and cut down to what sec:bl-detection, sec:bl-features and sec:bl-estimator state: file and
function names, the acoustic-index list and the two alternative detectors of the old page are dropped.

Writes chapter_5_methodology/baseline_pipeline.pdf (English) and baseline_pipeline_de.pdf (German).

    .venv/bin/python writings/thesis/figures/scripts/make_baseline_pipeline.py [--lang en|de|both]
"""
from __future__ import annotations
import argparse
import matplotlib.pyplot as plt
import make_aria_detector as A

OUT_DIR = A.HERE.parent / "images"
NAME = "baseline_pipeline"
W_CM, H_CM = 15.0, 9.6

TXT = {
    "en": dict(
        clips=("Clips of one aviary", ["2.75 s, 48 kHz"]),
        truth=("Populations of the dev aviaries", ["2 to 4 aviaries per species"]),
        aria=("ARIA (BirdNET + Perch v2)", ["minimum confidence 0.05,", "no species list"]),
        table=("Detection table", ["one row per clip and species,", "with a confidence"]),
        hours=("Audio hours T", ["sum of the", "segment durations"]),
        cwr=("CWR", ["sum of confidences", "per hour"]),
        bout=("Bout rate", ["bouts per hour,", "gap ≤ 6 s"]),
        occ=("Occupancy occ", ["share of audio", "with a detection"]),
        fi=("Flock index FI", ["acoustic indices", "of the raw audio"]),
        fcwr=("fCWR", ["CWR · (1 + FI · occ²)"]),
        rate=("Rate per bird", [r"$k$ = mean over $j$ of $f_j\,/\,N_j$", r"for the feature $f$"]),
        loo=("Leave-one-out over dev", ["lowest MAE chooses", "the feature per species"]),
        out=("Estimate", [r"$\hat{N} = \max(\mathrm{round}(f\,/\,k),\ 0)$"]),
        stages=("Stage 1\nDetection", "Stage 2\nFeatures", "Stage 3\nEstimator"),
        f="f",
        note="Chosen with ARIA: fCWR for the flamingo, CWR for the quelea, bout rate for the ibis.",
    ),
    "de": dict(
        clips=("Clips einer Voliere", ["ca. 3 s, 48 kHz"]),
        truth=("Bestände der dev-Volieren", ["2 bis 4 Volieren je Art"]),
        aria=("ARIA (BirdNET + Perch v2)", ["Mindestkonfidenz 0,05,", "ohne Artenliste"]),
        table=("Detektionstabelle", ["eine Zeile pro Clip und Art,", "mit Konfidenz"]),
        hours=("Audiostunden T", ["Summe der", "Segmentdauern"]),
        cwr=("CWR", ["Summe der Konfidenzen", "pro Stunde"]),
        bout=("Bout-Rate", ["Bouts pro Stunde,", "Lücke ≤ 6 s"]),
        occ=("Belegung occ", ["Anteil der Audio-", "dauer mit Detektion"]),
        fi=("Flock-Index FI", ["akustische Indizes", "des Roh-Audios"]),
        fcwr=("fCWR", ["CWR · (1 + FI · occ²)"]),
        rate=("Rate pro Tier", [r"$k$ = Mittel über $j$ von $f_j\,/\,N_j$", r"für das Merkmal $f$"]),
        loo=("Leave-one-out über dev", ["kleinster MAE wählt", "das Merkmal je Art"]),
        out=("Schätzung", [r"$\hat{N} = \max(\mathrm{round}(f\,/\,k),\ 0)$"]),
        stages=("Stufe 1\nDetektion", "Stufe 2\nMerkmale", "Stufe 3\nSchätzer"),
        f="f",
        note="Mit ARIA gewählt: fCWR für den Flamingo, CWR für den Blutschnabelweber, Bout-Rate für den Ibis.",
    ),
}


def figure(lang: str):
    t = TXT[lang]
    c = A.Canvas(W_CM, H_CM)
    L, R, LW, RW = 2.6, 9.0, 5.6, 5.8                      # left / right column
    lc, rc = L + LW / 2, R + RW / 2
    c.box(L, 0.1, LW, 0.95, *t["clips"], kind="io")
    c.box(R, 0.1, RW, 0.95, *t["truth"], kind="io")
    c.box(L, 1.45, LW, 1.15, *t["aria"])
    c.box(R, 1.45, RW, 1.15, *t["table"], kind="io")
    fw, fx = 2.9, [L + i * 3.1 for i in range(4)]          # four features, 2.6 .. 14.8
    for x, k in zip(fx, ("hours", "cwr", "bout", "occ")):
        c.box(x, 3.1, fw, 1.2, *t[k])
    c.box(L, 4.75, LW, 1.0, *t["fi"])
    c.box(R, 4.75, RW, 1.0, *t["fcwr"])
    c.box(L, 6.3, LW, 1.1, *t["rate"])
    c.box(R, 6.3, RW, 1.1, *t["loo"])
    c.box(5.0, 7.85, 7.0, 0.95, *t["out"], kind="io")
    for y, s in zip((2.03, 3.95, 6.85), t["stages"]):
        c.ax.text(0.1, y, s, ha="left", va="center", fontsize=A.TITLE_FS, fontweight="bold", linespacing=1.25)
    c.arrow([(lc, 1.05), (lc, 1.45)])
    c.arrow([(L + LW, 2.03), (R, 2.03)])
    bus = 2.85                                              # detection table -> the four features
    c.ax.plot([rc, rc], [2.6, bus], color=A.SUB, lw=0.8)
    c.ax.plot([fx[0] + fw / 2, fx[3] + fw / 2], [bus, bus], color=A.SUB, lw=0.8)
    for x in fx:
        c.arrow([(x + fw / 2, bus), (x + fw / 2, 3.1)])
    c.arrow([(L, 0.58), (L - 0.15, 0.58), (L - 0.15, 5.25), (L, 5.25)])          # raw audio -> flock index
    c.arrow([(L + LW, 5.25), (R, 5.25)])                    # FI -> fCWR
    c.arrow([(fx[1] + fw / 2, 4.3), (fx[1] + fw / 2, 4.5), (R + 1.0, 4.5), (R + 1.0, 4.75)])   # CWR -> fCWR
    c.arrow([(fx[3] + fw / 2, 4.3), (fx[3] + fw / 2, 4.75)])                                   # occ -> fCWR
    c.arrow([(rc, 5.75), (rc, 6.0), (lc, 6.0), (lc, 6.3)])                                     # feature f -> rate
    c.arrow([(R + RW, 0.58), (R + RW + 0.12, 0.58), (R + RW + 0.12, 6.85), (R + RW, 6.85)], dashed=True)
    c.arrow([(L + LW, 6.85), (R, 6.85)])
    c.arrow([(lc, 7.4), (lc, 7.85)])
    c.arrow([(rc, 7.4), (rc, 7.85)])
    c.ax.text(0.1, 9.1, t["note"], ha="left", va="center", fontsize=A.BODY_FS, color=A.MUTED)
    c.fig.canvas.draw()
    c.check_fit()
    return c.fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", choices=("en", "de", "both"), default="de")
    a = ap.parse_args()
    A.setup_mpl()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "de") if a.lang == "both" else (a.lang,):
        fig = figure(lang)
        out = OUT_DIR / f"{NAME}{'_de' if lang == 'de' else ''}.pdf"
        fig.savefig(out)
        plt.close(fig)
        print("wrote", out)


if __name__ == "__main__":
    main()

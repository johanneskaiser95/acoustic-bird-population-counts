#!/usr/bin/env python3
"""Figure in sec:m-rank1 (fig:m-rank1): the flamingo system of rank 1 (Yang et al.), training and use.

Taken over from bird_population/arbeiten/thesis/abbildungen/drawio/export/{3_Rank_1_training_data, 4_Rank_1_Mel-CRNN,
5_Rank_1_full_system} (draw.io pages of the old repo). Changed: drawn with matplotlib in the style of
make_aria_detector.py, both pages in one figure, cut down to what sec:m-rank1 states (all numbers there are checked
against r1_Yang_task6_technical_report.pdf, sections 2.2 to 2.5).

Writes chapter_5_methodology/rank1_system.pdf (English) and rank1_system_de.pdf (German).

    .venv/bin/python writings/thesis/figures/scripts/make_rank1_system.py [--lang en|de|both]
"""
from __future__ import annotations
import argparse
import matplotlib.pyplot as plt
import make_aria_detector as A

OUT_DIR = A.HERE.parent / "images"
NAME = "rank1_system"
W_CM, H_CM = 15.0, 6.6

TXT = {
    "en": dict(
        lane_t="Training on synthetic mixtures", lane_u="Use on an aviary",
        xc=("Xeno-canto", ["429 flamingo", "recordings"]),
        calls=("Single calls", ["BirdNET and Perch v2", "≥ 0.9, 2,587 calls", "of 0.12 to 1.50 s"]),
        clip=("Training clip", ["background + n calls", "+ 0 to 3 other species,", "each ±10 dB; label n"]),
        crnn=("Mel-CRNN", ["128 mel bands,", "3 conv blocks, BiGRU,", "output ≥ 0"]),
        bg=("Background", ["flamingo-free parts", "of the dev aviaries"]),
        clips=("Clips of one aviary", ["2.75 s, 48 kHz"]),
        count=("Mel-CRNN", [r"call count $p_t$", "per clip"]),
        feats=("Aviary features", [r"mean $\mu$ and standard", r"deviation $\sigma$ of $p_t$"]),
        ols=("Linear model", [r"$\hat{N} = w_1\mu + w_2\sigma + b$", "OLS on 4 dev aviaries,", "rounded"]),
        weights="trained weights",
        note="n = 0 to 50, 150 training and 10 validation clips each. Quelea and ibis use the baseline.",
    ),
    "de": dict(
        lane_t="Training auf synthetischen Mischungen", lane_u="Anwendung auf eine Voliere",
        xc=("Xeno-canto", ["429 Flamingo-", "Aufnahmen"]),
        calls=("Einzelrufe", ["BirdNET und Perch v2", "≥ 0,9; 2.587 Rufe", "von 0,12 bis 1,50 s"]),
        clip=("Trainings-Clip", ["Hintergrund + n Rufe", "+ 0 bis 3 andere Arten,", "je ±10 dB; Label n"]),
        crnn=("Mel-CRNN", ["128 Mel-Bänder,", "3 Faltungsblöcke, BiGRU,", "Ausgabe ≥ 0"]),
        bg=("Hintergrund", ["flamingofreie Abschnitte", "der dev-Volieren"]),
        clips=("Clips einer Voliere", ["ca. 3 s, 48 kHz"]),
        count=("Mel-CRNN", [r"Rufzahl $p_t$", "pro Clip"]),
        feats=("Merkmale der Voliere", [r"Mittel $\mu$ und Standard-", r"abweichung $\sigma$ von $p_t$"]),
        ols=("Lineares Modell", [r"$\hat{N} = w_1\mu + w_2\sigma + b$", "OLS an 4 dev-Volieren,", "gerundet"]),
        weights="trainierte Gewichte",
        note="n = 0 bis 50, je 150 Trainings- und 10 Validierungs-Clips. Blutschnabelweber und Ibis: Baseline.",
    ),
}


def figure(lang: str):
    t = TXT[lang]
    c = A.Canvas(W_CM, H_CM)
    bw, gap = 3.4, 0.4
    x = [0.1 + i * (bw + gap) for i in range(4)]            # 0.1, 3.9, 7.7, 11.5 -> right edge 14.9
    c.ax.text(0.1, 0.25, t["lane_t"], ha="left", va="center", fontsize=A.TITLE_FS, fontweight="bold")
    y1, h1 = 0.55, 1.45
    c.box(x[0], y1, bw, h1, *t["xc"], kind="io")
    c.box(x[1], y1, bw, h1, *t["calls"])
    c.box(x[2], y1, bw, h1, *t["clip"])
    c.box(x[3], y1, bw, h1, *t["crnn"])
    c.box(x[2], 2.4, bw, 0.95, *t["bg"], kind="io")
    for i in range(3):
        c.arrow([(x[i] + bw, y1 + h1 / 2), (x[i + 1], y1 + h1 / 2)])
    c.arrow([(x[2] + bw / 2, 2.4), (x[2] + bw / 2, y1 + h1)])
    c.ax.text(0.1, 3.95, t["lane_u"], ha="left", va="center", fontsize=A.TITLE_FS, fontweight="bold")
    y2, h2 = 4.25, 1.45
    c.box(x[0], y2, bw, h2, *t["clips"], kind="io")
    c.box(x[1], y2, bw, h2, *t["count"])
    c.box(x[2], y2, bw, h2, *t["feats"])
    c.box(x[3], y2, bw, h2, *t["ols"], kind="io")
    for i in range(3):
        c.arrow([(x[i] + bw, y2 + h2 / 2), (x[i + 1], y2 + h2 / 2)])
    wy = 3.65                                                # trained weights: top-right CRNN -> bottom CRNN
    c.arrow([(x[3] + bw / 2, y1 + h1), (x[3] + bw / 2, wy), (x[1] + bw / 2, wy), (x[1] + bw / 2, y2)], dashed=True)
    c.ax.text(x[3] + bw / 2 - 0.1, wy - 0.08, t["weights"], ha="right", va="bottom", fontsize=A.BODY_FS,
              color=A.MUTED)
    c.ax.text(0.1, 6.2, t["note"], ha="left", va="center", fontsize=A.BODY_FS, color=A.MUTED)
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

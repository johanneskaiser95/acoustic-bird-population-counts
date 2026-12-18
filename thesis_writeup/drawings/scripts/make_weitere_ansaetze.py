#!/usr/bin/env python3
"""Figures of the appendix "Weitere Ansätze zur Bestandsschätzung": one block diagram per discarded approach.

Why one script: the six diagrams share layout and style (make_aria_detector.Canvas) and are read side by side.
Source of the pipelines: bird_population/results/08_verworfene_ansaetze/custom_{5,8,7,3,1,4}.md (section
"Datenfluss" / "Versuchsaufbau"); simplified, German, without result numbers.

    python make_weitere_ansaetze.py   -> ../images/ansatz_<name>_de.pdf (six files)
"""
from __future__ import annotations
import matplotlib.pyplot as plt
import make_aria_detector as A

W = 15.0
OUT = A.HERE.parent / "images"


def chain(boxes, h=1.6, note=None):
    """One row of boxes joined by arrows; first and last box are input and output."""
    n, gap = len(boxes), 0.35
    bw = (W - 0.2 - gap * (n - 1)) / n
    c = A.Canvas(W, h + 0.3 + (0.45 if note else 0))
    for i, (title, lines) in enumerate(boxes):
        x = 0.1 + i * (bw + gap)
        c.box(x, 0.15, bw, h, title, lines, kind="io" if i in (0, n - 1) else "comp")
        if i:
            c.arrow([(x - gap, 0.15 + h / 2), (x, 0.15 + h / 2)])
    if note:
        c.ax.text(0.1, h + 0.5, note, ha="left", va="center", fontsize=A.BODY_FS, color=A.MUTED)
    return c


def two_rows(top, bottom, merge, out, note=None):
    """Two rows of two boxes each feed a tall box, followed by the output box."""
    bw, gap, h, y1, y2 = 3.4, 0.4, 1.6, 0.15, 2.15
    x = [0.1 + i * (bw + gap) for i in range(4)]
    c = A.Canvas(W, y2 + h + 0.15 + (0.45 if note else 0))
    for y, row in ((y1, top), (y2, bottom)):
        c.box(x[0], y, bw, h, *row[0], kind="io")
        c.box(x[1], y, bw, h, *row[1])
        c.arrow([(x[0] + bw, y + h / 2), (x[1], y + h / 2)])
        c.arrow([(x[1] + bw, y + h / 2), (x[2], y + h / 2)])
    c.box(x[2], y1, bw, y2 + h - y1, *merge)
    c.box(x[3], y1, bw, y2 + h - y1, *out, kind="io")
    c.arrow([(x[2] + bw, (y1 + y2 + h) / 2), (x[3], (y1 + y2 + h) / 2)])
    if note:
        c.ax.text(0.1, y2 + h + 0.35, note, ha="left", va="center", fontsize=A.BODY_FS, color=A.MUTED)
    return c


FIGS = {
    "stereo": lambda: two_rows(
        [("Stereo-Aufnahme", ["linker und rechter Kanal"]),
         ("Kohärenz", ["zwischen den Kanälen,", "im Band der Zielart"])],
        [("Clips einer Voliere", ["ein Kanal"]),
         ("Rufzähler", ["Rufe je Clip,", "p99 je Voliere"])],
        ("Korrigiertes Merkmal", ["p99 / Kohärenz"]),
        ("Rate pro Tier", ["Bestand der Voliere"]),
        note="Volieren ohne nutzbares Stereo-Signal: Schätzung des vorgeschlagenen Systems."),
    "inventar": lambda: chain(
        [("Clips", ["einer Voliere"]),
         ("ARIA", ["Detektionen", "aller Arten"]),
         ("Abgleich", ["mit der Artenliste", "der Volieren"]),
         ("Bereinigung", ["fremde Arten entfernen", "oder der Zielart", "zuschlagen"]),
         ("Schätzer", ["der Baseline:", "Bestand der Voliere"])]),
    "kurvenform": lambda: two_rows(
        [("Simulierte Volieren", ["bekannter Bestand"]),
         ("Form der Kurve", ["Merkmal → Bestand,", "fünf Kurven zur Wahl"])],
        [("dev-Volieren", ["zwei bis vier je Art"]),
         ("Skalenfaktor", ["ein Parameter"])],
        ("Kurve × Skala", ["Merkmal der Voliere", "einsetzen"]),
        ("Bestand der Voliere", ["mit 95-%-Intervall"])),
    "hierarchisch": lambda: chain(
        [("Clips", ["aller Volieren"]),
         ("ARIA", ["Detektionen", "aller Arten"]),
         ("CWR je Paar", ["Paar = Art in", "einer Voliere"]),
         ("Modell", ["hierarchisch, Fit über", "alle dev-Paare"]),
         ("Umkehrung", ["Bestand je Paar"])]),
    "stimmen": lambda: chain(
        [("Clips mit Ibis", ["ARIA-Konfidenz", "≥ 0,3"]),
         ("Isolierte Rufe", ["Ereignisse der", "Bandenergie"]),
         ("Encoder", ["Einbettung je Ruf"]),
         ("Clustering", ["agglomerativ,", "Kosinus-Abstand"]),
         ("Zahl der Cluster", ["= Bestand", "der Voliere"])],
        note="Encoder und Schwelle des Clusterings stammen aus synthetischen Volieren; keine Kalibrierung auf dev."),
    "nmixture": lambda: chain(
        [("Clips", ["einer Voliere"]),
         ("Rufzähler", ["Rufe je Clip"]),
         ("N-Mixture-Modell", ["Clip = wiederholte", "Zählung"]),
         ("Likelihood", ["Bestand und Nachweis-", "wahrscheinlichkeit"]),
         ("Bestand", ["der Voliere, mit", "95-%-Intervall"])]),
}

if __name__ == "__main__":
    A.setup_mpl()
    for name, make in FIGS.items():
        c = make()
        c.fig.canvas.draw()
        c.check_fit()
        c.fig.savefig(OUT / f"ansatz_{name}_de.pdf")
        plt.close(c.fig)
        print("wrote", OUT / f"ansatz_{name}_de.pdf")

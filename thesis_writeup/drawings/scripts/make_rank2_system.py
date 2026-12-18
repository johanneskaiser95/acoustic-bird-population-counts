#!/usr/bin/env python3
"""Figure in sec:systeme (fig:rang2-system): the flamingo system of rank 2 (Leon Rojas et al.).

All numbers are those of sec:m-rank2 in bird_sound_analysis/writings/thesis_german (checked there against
r2_LeonRojas_task6_technical_report.pdf, sections 2.1, 2.2, 3). Style and canvas of make_rank1_system.py.

    python make_rank2_system.py   -> ../images/rank2_system_de.pdf
"""
from __future__ import annotations
import matplotlib.pyplot as plt
import make_aria_detector as A

OUT = A.HERE.parent / "images" / "rank2_system_de.pdf"
W_CM, H_CM = 15.0, 4.5

T = dict(
    clips=("Clips einer Voliere", ["ca. 3 s, 48 kHz"]),
    aria=("ARIA", ["dev: 87 Arten,", "eval: 67 Arten"]),
    fcwr=("fCWR", ["wie in der Baseline:", "CWR · (1 + FI · occ²)"]),
    band=("Bandpass", ["400 bis 1500 Hz,", r"Spektrogramm $S_{\mathrm{band}}$"]),
    open=("Zwei Öffnungen", ["1 × 20 und 10 × 1 Zellen;", "Maximum = strukturierter", "Anteil"]),
    ratio=("Bandverhältnis", ["Energie des Rests /", "Energie des Bands,", "Mittel über die Clips"]),
    lin=("Gerade", [r"$x$ = fCWR · Bandverhältnis", r"$\hat{N} = 2{,}03\,x - 21{,}59$", "OLS an 4 dev-Volieren"]),
    note="Nur Flamingo. Blutschnabelweber und Ibis: Ratenmodelle der Baseline.",
)


def figure():
    c = A.Canvas(W_CM, H_CM)
    bw, gap, h = 3.4, 0.4, 1.6
    x = [0.1 + i * (bw + gap) for i in range(4)]
    y1, y2 = 0.15, 2.15
    c.box(x[0], y1, bw, h, *T["clips"], kind="io")
    c.box(x[1], y1, bw, h, *T["aria"])
    c.box(x[2], y1, bw, h, *T["fcwr"])
    c.box(x[0], y2, bw, h, *T["band"])
    c.box(x[1], y2, bw, h, *T["open"])
    c.box(x[2], y2, bw, h, *T["ratio"])
    c.box(x[3], y1, bw, y2 + h - y1, *T["lin"], kind="io")
    for y in (y1, y2):
        for i in range(3):
            c.arrow([(x[i] + bw, y + h / 2), (x[i + 1], y + h / 2)])
    c.arrow([(x[0] + bw / 2, y1 + h), (x[0] + bw / 2, y2)])
    c.ax.text(0.1, 4.15, T["note"], ha="left", va="center", fontsize=A.BODY_FS, color=A.MUTED)
    c.fig.canvas.draw()
    c.check_fit()
    return c.fig


if __name__ == "__main__":
    A.setup_mpl()
    fig = figure()
    fig.savefig(OUT)
    plt.close(fig)
    print("wrote", OUT)

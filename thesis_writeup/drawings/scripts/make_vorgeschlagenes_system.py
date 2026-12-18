#!/usr/bin/env python3
"""Schaubild: Baseline gegen vorgeschlagenes System entlang der drei Stufen (Flamingo-Pfad).

Warum: zeigt in einem Bild, was am vorgeschlagenen System anders ist; geändert sind nur Stufe 1 und 2.
Quelle der Angaben: tab:m-system-map und tab:ea-switches der deutschen Fassung (bird_sound_analysis).
    python drawings/scripts/make_vorgeschlagenes_system.py  ->  drawings/images/vorgeschlagenes_system.pdf
"""
import matplotlib.pyplot as plt
import make_aria_detector as A

W, H = 15.0, 6.9


def figure():
    c = A.Canvas(W, H)
    xs, bw = (2.7, 6.9, 11.1), 3.8
    for x, s in zip(xs, ("Stufe 1 · Clip-Signal", "Stufe 2 · Aggregation", "Stufe 3 · Schätzer")):
        c.ax.text(x + bw / 2, 0.25, s, ha="center", va="center", fontsize=A.TITLE_FS, fontweight="bold")
    rows = [
        (0.6, "Baseline\n(Rang 4)", "io",
         [("ARIA-Detektor", ["Summe der Konfidenzen", "der Zielart je Segment"]),
          ("Mittel (CWR)", ["× Flock-Faktor", "über die ganze Voliere"]),
          ("Rate pro Tier", ["durch den Ursprung,", "1 Parameter"])]),
        (2.75, "Vorgeschlagenes\nSystem", "comp",
         [("Rufzähler (Mel-CRNN)", ["Rufe je Clip, Median", "über 3 Zähler-Seeds"]),
          ("Oberer Rand (p99)", ["99-%-Quantil, ohne", "Flock-Faktor"]),
          ("Rate pro Tier", ["unverändert,", "1 Parameter"])]),
    ]
    for y, name, kind, cells in rows:
        c.ax.text(0.1, y + 0.75, name, ha="left", va="center", fontsize=A.TITLE_FS, fontweight="bold", linespacing=1.25)
        for i, (x, (title, lines)) in enumerate(zip(xs, cells)):
            c.box(x, y, bw, 1.5, title, lines, kind="io" if (kind == "io" or i == 2) else "comp")
            if i:
                c.arrow([(xs[i - 1] + bw, y + 0.75), (x, y + 0.75)])
    c.box(2.7, 4.95, 8.0, 1.2, "Training des Zählers", ["Clips aus einzelnen Xeno-canto-Rufen + Volierenhintergrund,",
                                                       "bekannte Rufzahl je Clip; ein Netz je Art"], kind="opt")
    c.arrow([(4.6, 4.95), (4.6, 4.25)], dashed=True)
    c.box(11.1, 4.95, 3.8, 1.2, "Kalibrierung", ["2–4 dev-Volieren mit", "Bestand; beide Systeme"], kind="opt")
    c.arrow([(13.0, 4.95), (13.0, 4.25)], dashed=True)
    c.ax.text(0.1, 6.55, "Grau: Veränderungen im Vergleich zu der Baseline. Blutschnabelweber: Baseline-Pfad; Ibis: Zähler, "
              "Mittel der oberen 1 % je Tag.", ha="left", va="center", fontsize=A.BODY_FS, color=A.MUTED)
    c.fig.canvas.draw(); c.check_fit()
    return c.fig


if __name__ == "__main__":
    A.setup_mpl()
    f = figure(); out = A.HERE.parent / "images/vorgeschlagenes_system.pdf"; f.savefig(out); plt.close(f); print("wrote", out)

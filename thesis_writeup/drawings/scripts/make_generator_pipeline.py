#!/usr/bin/env python3
"""Schaubild: Versuchsaufbau der Rufgenerierung, vom Trainingsruf bis zu den drei Bewertungen.

Warum: ein Bild für alle Tabellen zu Forschungsfrage 2 (Erkennung, Verteilungsmaße, Zähler).
Quelle der Angaben: bird_population/data_gen (config.py, model.py, README.md) und 6.2.1 der deutschen Fassung.
    python drawings/scripts/make_generator_pipeline.py
Schreibt drawings/images/generator_pipeline.pdf (Arbeit, Präsentation) und generator_pipeline_bigvgan.pdf: Nur die
Ergebnisfassung vergleicht auch BigVGAN-v2.
"""
import matplotlib.pyplot as plt
import make_aria_detector as A

W, H = 15.0, 9.3


def figure(bigvgan=False):
    c = A.Canvas(W, H)
    c.box(0.2, 0.1, 4.6, 1.25, "Xeno-canto-Rufe", ["8 Arten, 1.163–12.000 Rufe je Art", "Train / Val / Test"], kind="io")
    c.box(5.2, 0.1, 4.6, 1.25, "Spektrogramm", ["log. Betrag, 256 × 384,", "32 kHz, FFT 512, Hop 128"], kind="io")
    c.box(10.2, 0.1, 4.6, 1.25, "Bedingung", ["Art, Ruftyp, Dauer, Stimme;", "10 % Dropout für Guidance"], kind="io")
    c.box(2.7, 1.95, 9.6, 1.25, "Generator: U-Net mit Conditional Flow Matching (17 Mio. Parameter)",
          ["ein Modell für 8 Arten oder eines je Art; Euler, 50 Schritte, Guidance g"])
    c.arrow([(2.5, 1.35), (2.5, 1.65), (5.0, 1.65), (5.0, 1.95)])
    c.arrow([(7.5, 1.35), (7.5, 1.95)])
    c.arrow([(12.5, 1.35), (12.5, 1.65), (10.0, 1.65), (10.0, 1.95)])
    c.box(2.7, 3.7, 9.6, 1.05, "Vocoder", ["Griffin-Lim (64 Iterationen) · Vocos (selbst trainiert)"
                                          + (" · BigVGAN-v2 (Fine-Tuning)" if bigvgan else "")])
    c.arrow([(7.5, 3.2), (7.5, 3.7)])
    c.box(4.5, 5.2, 6.0, 0.9, "Erzeugter Ruf", ["gepaart mit einem echten Testruf"], kind="io")
    c.arrow([(7.5, 4.75), (7.5, 5.2)])
    xs, bw = (0.2, 5.2, 10.2), 4.6
    mid = [("Clip mit Volierenhintergrund", ["4 Detektoren: ARIA, BirdNET,", "Perch v2, BirdSet"]),
           ("Perch-Embedding", ["erzeugte gegen echte", "Testrufe je Art"]),
           ("Zwillinge im Zählertraining", ["Variante B: zur Hälfte,", "Variante C: ganz erzeugt"])]
    out = [("Erkennungsrate", ["Anteil der Clips, in denen", "die Art gemeldet wird"]),
           ("Fréchet Distance, Vielfalt", ["Nähe zur echten Verteilung,", "Streuung der Rufe"]),
           ("Bestandsfehler (MAE)", ["echte Volieren,", "dev-LOO und eval"])]
    for x, m, o in zip(xs, mid, out):
        c.box(x, 6.6, bw, 1.15, *m)
        c.box(x, 8.05, bw, 1.15, *o, kind="io")
        c.arrow([(x + bw / 2, 7.75), (x + bw / 2, 8.05)])
    c.ax.plot([2.5, 12.5], [6.35, 6.35], color=A.SUB, lw=0.8)
    c.ax.plot([7.5, 7.5], [6.1, 6.35], color=A.SUB, lw=0.8)
    for x in xs:
        c.arrow([(x + bw / 2, 6.35), (x + bw / 2, 6.6)])
    c.fig.canvas.draw(); c.check_fit()
    return c.fig


if __name__ == "__main__":
    A.setup_mpl()
    for name, big in (("generator_pipeline", False), ("generator_pipeline_bigvgan", True)):
        f = figure(big); out = A.HERE.parent / f"images/{name}.pdf"; f.savefig(out); plt.close(f); print("wrote", out)

#!/usr/bin/env python3
"""Schaubild: Verteilung der Arbeitspakete durch den Scheduler auf PC, Cluster und Laptop.

Warum: Kapitel Arbeitsweise; zeigt Richtung der Verbindungen (Push per SSH, Pull durch den Cluster) und die Kriterien.
Quelle: scheduler/README.md, scheduler/config/{hosts,budget}.json, bird_population/results/09_rechenaufwand/README.md.
    python drawings/scripts/make_scheduler.py  ->  drawings/images/scheduler.pdf
"""
import matplotlib.pyplot as plt
import make_aria_detector as A

W, H = 15.0, 6.4


def figure():
    c = A.Canvas(W, H)
    c.box(0.2, 0.1, 4.4, 1.3, "Arbeitspakete", ["Tasks als JSON: Skript, RAM, VRAM,", "Threads, Dauer, Abhängigkeiten"], kind="io")
    c.box(5.3, 0.1, 4.4, 1.3, "Scheduler (auf dem PC)", ["eine Warteschlange, Reservierung", "von RAM, VRAM und Threads"])
    c.box(10.4, 0.1, 4.4, 1.3, "Dashboard", ["Auslastung je Rechner,", "Queue, Stand der Arbeitspakete"], kind="io")
    c.arrow([(4.6, 0.75), (5.3, 0.75)]); c.arrow([(9.7, 0.75), (10.4, 0.75)])
    c.ax.plot([0.2, 14.8], [2.25, 2.25], color=A.SUB, lw=0.8, ls=(0, (3, 2)))
    c.ax.text(14.8, 2.07, "Tailscale-VPN", ha="right", va="center", fontsize=A.BODY_FS, color=A.MUTED)
    xs, bw = (0.2, 5.2, 10.2), 4.6
    m = [("Laptop", ["kleine Tasks bis 2 h,", "höchstens 1 Job; Push per SSH"]),
         ("PC", ["RTX 5090 (32 GB), Ryzen 9 7950X,", "32 Threads, 91 GB RAM; Standard"]),
         ("Uni-Cluster", ["4 × A100 (geteilt), bis 6 Jobs", "je ≤ 11 h; holt Tasks selbst (Pull)"])]
    for x, k in zip(xs, m):
        c.box(x, 2.9, bw, 1.3, *k)
    c.arrow([(7.5, 1.4), (7.5, 2.9)])
    c.arrow([(6.2, 1.4), (6.2, 1.85), (2.5, 1.85), (2.5, 2.9)])
    c.arrow([(12.5, 2.9), (12.5, 1.85), (8.8, 1.85), (8.8, 1.4)])
    c.box(0.2, 4.75, 14.6, 1.15, "Kriterien der Verteilung",
          ["Rechenzeit: geschätzte Dauer gegen die Grenze des Rechners · VRAM und RAM: Reservierung",
           "Bandbreite: Tasks mit großen Daten bleiben auf dem PC, wo das Korpus liegt"], kind="opt")
    c.fig.canvas.draw(); c.check_fit()
    return c.fig


if __name__ == "__main__":
    A.setup_mpl()
    f = figure(); out = A.HERE.parent / "images/scheduler.pdf"; f.savefig(out); plt.close(f); print("wrote", out)

#!/usr/bin/env python3
"""Figure fig:zaehler: the call counter (Mel-CRNN) of the proposed system, network and training, with pictograms.

Numbers from tab:zaehler (writings/results/chapters/bestand.tex). Waveforms and spectrogram are real: one mixture
built here from the counter's own pools (background without flamingo detection, 3 flamingo calls, 1 interference call);
position and level of the calls are chosen for legibility. Conv, GRU, Softplus and loss pictograms are schematic.

    ~/projects/birds_counting/.venv/bin/python make_rufzaehler.py   -> ../images/rufzaehler_de.pdf
"""
from __future__ import annotations
import csv
import sys
from pathlib import Path
import numpy as np
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import make_aria_detector as A

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else A.HERE.parent / "images" / "rufzaehler_de.pdf"
POOL = Path.home() / "projects/bird_population/data/synthetic_flamingo"
SR, DUR, CLIP = 32_000, 3.0, 2.75
MEL = dict(n_fft=1024, hop_length=320, n_mels=128, fmin=50, fmax=12_000)
W_CM, H_CM = 15.0, 8.75
TEAL, ORANGE, GREY = "#0F7B6C", "#C8692B", "#9AA8A2"
T_CALLS, T_INTERF = (0.35, 1.15, 2.2), 1.7


def load(p):
    y, sr = sf.read(POOL / p, dtype="float32")
    assert sr == SR
    return y / np.abs(y).max()


def mixture():
    """Background, calls and interference as separate 3 s tracks."""
    def pick(name, lo, hi, n):
        rows = [r for r in csv.DictReader(open(POOL / name)) if lo <= float(r["duration"]) <= hi]
        return [rows[i]["path"] for i in np.linspace(0, len(rows) - 1, n + 2).astype(int)[1:-1]]
    n = int(SR * DUR)
    bg = load("background/dev_aviary_6_rec_d2_05_56_03.500000.wav")[:n]
    bg = 0.12 * np.pad(bg, (0, n - len(bg)))
    calls, interf = np.zeros(n, "float32"), np.zeros(n, "float32")
    for t, p in zip(T_CALLS, pick("snippets_flamingo_v2.csv", 0.3, 0.45, 3)):
        s = load(p); calls[int(t * SR):][:len(s)] += 0.8 * s
    s = load(pick("snippets_interference_v2.csv", 0.25, 0.35, 1)[0])
    interf[int(T_INTERF * SR):][:len(s)] += 0.55 * s
    return bg, calls, interf


def wave(ax, y, x, yc, w, h, color, scale=1.0):
    """Min/max envelope of y, centred on yc, in canvas cm."""
    k = 220
    b = y[:len(y) // k * k].reshape(k, -1)
    xs = x + (np.arange(k) + 0.5) / k * w
    ax.vlines(xs, yc - b.max(1) * scale * h / 2, yc - b.min(1) * scale * h / 2 + 0.008, color=color, lw=0.55, zorder=4)


def panel(c, x, y, w, h, title, lines, kind="comp"):
    """Box with the text at the bottom, the space above is free for the pictogram."""
    face, edge, ls, lw = A.KIND[kind]
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=face, ec=edge, ls=ls, lw=lw, zorder=2)
    c.ax.add_patch(p)
    bh = 1.3 * A.BODY_FS * A.PT
    y0 = y + h - 0.12 - bh * len(lines)
    txt = [c.ax.text(x + w / 2, y0 - 0.2, title, ha="center", va="center", fontsize=A.TITLE_FS, fontweight="bold", zorder=5)]
    for i, ln in enumerate(lines):
        txt.append(c.ax.text(x + w / 2, y0 + bh * (i + 0.5), ln, ha="center", va="center", fontsize=A.BODY_FS,
                             color=A.MUTED, zorder=5))
    c.boxes.append((p, txt))


def draw_conv(ax, x, y, w, h):
    """Three stacks of feature maps: smaller maps, more channels."""
    for cx, s, n in ((0.2, 0.92, 3), (0.53, 0.62, 5), (0.82, 0.38, 7)):
        for i in range(n):
            d = 0.055 * (i - (n - 1) / 2)
            ax.add_patch(Rectangle((x + cx * w + d - s * 0.31, y + h / 2 - s / 2 + d), s * 0.62, s, fc="white" if i < n - 1 else "#A9CFC8",
                                   ec=TEAL, lw=0.6, zorder=4 + i * 0.01))


def draw_gru(ax, x, y, w, h):
    """Two bidirectional layers, unrolled over time."""
    xs = x + w * np.linspace(0.13, 0.87, 4)
    for ly in (y + h * 0.24, y + h * 0.76):
        for a, b in zip(xs[:-1], xs[1:]):
            for p, q, dy, col in ((a, b, -0.075, TEAL), (b, a, 0.075, ORANGE)):
                s = np.sign(q - p) * 0.17
                ax.add_patch(FancyArrowPatch((p + s, ly + dy), (q - s, ly + dy), arrowstyle="-|>", mutation_scale=4,
                                             shrinkA=0, shrinkB=0, color=col, lw=0.7, zorder=4))
        for a in xs:
            ax.add_patch(Circle((a, ly), 0.16, fc="white", ec=A.INK, lw=0.7, zorder=5))
    for a in xs:
        ax.add_patch(FancyArrowPatch((a, y + h * 0.76 - 0.17), (a, y + h * 0.24 + 0.17), arrowstyle="-|>", mutation_scale=4,
                                     shrinkA=0, shrinkB=0, color=A.SUB, lw=0.6, zorder=4))


def curve(ax, x, y, w, h, xs, ys, xlabel, ylabel=None, mark=None):
    """Small plot with two axis lines."""
    X = lambda v: x + (v - xs[0]) / (xs[-1] - xs[0]) * w
    Y = lambda v: y + h - v / ys.max() * h
    ax.plot([x, x + w], [y + h, y + h], color=A.SUB, lw=0.6, zorder=4)
    ax0 = 0 if xs[0] < 0 else xs[0]
    ax.plot([X(ax0)] * 2, [y, y + h], color=A.SUB, lw=0.6, zorder=4)
    ax.plot(X(xs), Y(ys), color=TEAL, lw=1.4, zorder=5)
    ax.text(x + w + 0.08, y + h, xlabel, ha="left", va="center", fontsize=A.BODY_FS, color=A.MUTED, zorder=5)
    if ylabel:
        ax.text(X(ax0) - 0.08, y + 0.08, ylabel, ha="right", va="center", fontsize=A.BODY_FS, color=A.MUTED, zorder=5)
    if mark:
        v, lab = mark
        ax.add_patch(Circle((X(v), y + h), 0.06, fc=ORANGE, ec="none", zorder=6))
        ax.text(X(v), y + h + 0.2, lab, ha="center", va="center", fontsize=A.BODY_FS, color=ORANGE, zorder=6)


def figure():
    bg, calls, interf = mixture()
    mix = bg + calls + interf
    mix = mix / np.abs(mix).max()
    clip = mix[:int(CLIP * SR)]
    c = A.Canvas(W_CM, H_CM)
    ax = c.ax
    bw, gap, h1 = 2.68, 0.35, 2.75
    x = [0.1 + i * (bw + gap) for i in range(5)]
    ax.text(0.1, 0.25, "Netz (0,95 Mio. Parameter)", ha="left", va="center", fontsize=A.TITLE_FS, fontweight="bold")
    y1, ih = 0.55, 1.2
    texts = [("Clip", ["32 kHz,", "erste 2,75 s"]), ("Log-Mel", ["128 Bänder,", "50 bis 12.000 Hz"]),
             ("3 Faltungsblöcke", ["32, 64 und", "128 Kanäle"]), ("BiGRU", ["2 Schichten,", "128 Einheiten"]),
             ("Softplus", [r"Rufzahl $\hat{y} \geq 0$", "je Clip"])]
    for i, (t, l) in enumerate(texts):
        panel(c, x[i], y1, bw, h1, t, l, kind="io" if i == 0 else "comp")
    iy, iw = y1 + 0.2, bw - 0.4
    wave(ax, clip, x[0] + 0.2, iy + ih / 2, iw, ih, A.INK)
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=clip, sr=SR, **MEL), ref=np.max)
    ax.imshow(S, origin="upper", extent=(x[1] + 0.2, x[1] + 0.2 + iw, iy, iy + ih), aspect="auto", cmap="magma",
              vmin=-60, vmax=0, interpolation="bilinear", zorder=4)
    ax.set_xlim(0, W_CM); ax.set_ylim(H_CM, 0)
    draw_conv(ax, x[2] + 0.2, iy, iw, ih)
    draw_gru(ax, x[3] + 0.15, iy, bw - 0.3, ih)
    v = np.linspace(-4, 4, 100)
    curve(ax, x[4] + 0.35, iy + 0.05, bw - 0.95, ih - 0.15, v, np.log1p(np.exp(v)), "", r"$\hat{y}$")
    for i in range(4):
        c.arrow([(x[i] + bw, y1 + h1 / 2), (x[i + 1], y1 + h1 / 2)])

    y2, h2, wm = 4.5, 3.65, 2 * bw + gap
    ax.text(0.1, 4.2, "Training", ha="left", va="center", fontsize=A.TITLE_FS, fontweight="bold")
    face, edge, ls, lw = A.KIND["io"]
    p = FancyBboxPatch((x[0], y2), wm, h2, boxstyle="round,pad=0,rounding_size=0.12", fc=face, ec=edge, ls=ls, lw=lw, zorder=2)
    ax.add_patch(p)
    tx = [ax.text(x[0] + wm / 2, y2 + 0.27, "Trainings-Clip (Mischung, 3,0 s)", ha="center", va="center",
                  fontsize=A.TITLE_FS, fontweight="bold", zorder=5)]
    rows = [("", "Hintergrund aus\neiner dev-Voliere", bg, GREY, 2.6), ("+", "$y$ Einzelrufe\nder Zielart", calls, TEAL, 1),
            ("+", "0 bis 3 Störrufe\naus Xeno-canto", interf, ORANGE, 1), ("=", "Mischung", mix, A.INK, 1)]
    for i, (sign, lab, sig, col, sc) in enumerate(rows):
        yc = y2 + 0.86 + i * 0.77
        tx.append(ax.text(x[0] + 0.25, yc, sign, ha="center", va="center", fontsize=9, fontweight="bold", zorder=5))
        tx.append(ax.text(x[0] + 0.45, yc, lab, ha="left", va="center", fontsize=A.BODY_FS, color=A.MUTED, linespacing=1.15, zorder=5))
        ax.plot([x[0] + 2.65, x[0] + wm - 0.2], [yc, yc], color=col, lw=0.4, zorder=3)
        wave(ax, sig, x[0] + 2.65, yc, wm - 2.85, 0.66, col, sc)
    ax.plot([x[0] + 0.15, x[0] + wm - 0.15], [y2 + 0.86 + 2.5 * 0.77] * 2, color=A.GRID, lw=0.7, zorder=3)
    c.boxes.append((p, tx))

    xl = x[3]
    panel(c, xl, y2, wm, h2, "Loss", [r"Mittel von $(\sqrt{y} - \sqrt{\hat{y}})^2$", "", "AdamW, Learning Rate 3·10⁻⁴, Batch 32"])
    v = np.linspace(0, 12, 200)
    curve(ax, xl + 1.3, y2 + 0.35, wm - 2.6, 1.45, v, (np.sqrt(3) - np.sqrt(v)) ** 2, r"$\hat{y}$", "Loss", mark=(3, r"$\hat{y} = y$"))
    c.arrow([(x[0] + bw / 2, y2), (x[0] + bw / 2, y1 + h1)])
    c.arrow([(x[4] + bw / 2, y1 + h1), (x[4] + bw / 2, y2)])
    c.arrow([(x[0] + wm, y2 + h2 / 2), (xl, y2 + h2 / 2)])
    mid = (x[0] + wm + xl) / 2
    ax.text(mid, y2 + h2 / 2 - 0.25, "Label $y$", ha="center", va="center", fontsize=A.BODY_FS)
    ax.text(mid, y2 + h2 / 2 + 0.25, "(hier $y$ = 3)", ha="center", va="center", fontsize=A.BODY_FS, color=TEAL)
    ax.text(0.1, 8.5, "Ein Netz je Art. Die Seeds 0 bis 2 bilden das System (Median der drei Rufzahlen).", ha="left",
            va="center", fontsize=A.BODY_FS, color=A.MUTED)
    c.fig.canvas.draw()
    c.check_fit()
    return c.fig


if __name__ == "__main__":
    A.setup_mpl()
    fig = figure()
    fig.savefig(OUT, dpi=300)
    plt.close(fig)
    print("wrote", OUT)

#!/usr/bin/env python3
"""Figure fig:unet: the U-Net of the call generator (sec:rufe-aufbau), with the feature maps drawn as slabs.

Numbers from bird_population/data_gen/model.py (UNet, ch = (48, 96, 160, 256), emb = 256) and config.py (256 bins,
384 frames). Input, output and the strip are real: one real ibis test call (slide "Hörbeispiele", XC1043690) as the
generator sees it (log magnitude scaled to [-1, 1]), mixed with noise along the training path; the output is the target
velocity x1 - x0, not a prediction. Slab height and width follow the map size, the number of sheets the channels (both not to scale).

    ~/projects/birds_counting/.venv/bin/python make_unet.py   -> ../images/unet_de.pdf
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import make_aria_detector as A

ROOT = A.HERE.parents[1]
WAV = ROOT / "writings/presentation/variant_1/audio/hadada_echt.wav"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else A.HERE.parent / "images" / "unet_de.pdf"
W_CM, H_CM = 15.0, 10.1
SR, N_FFT, HOP, BINS, FRAMES, REF_RMS = 32_000, 512, 128, 256, 384, 0.05
LEVELS = ((48, "128 × 192", 1.35, 2), (96, "64 × 96", 1.02, 3), (160, "32 × 48", 0.74, 5), (256, "16 × 24", 0.5, 7))
T_IN = 0.5
TEAL, LIGHT, ORANGE = "#0F7B6C", "#A9CFC8", "#C8692B"


def call():
    y, sr = sf.read(WAV, dtype="float32")
    assert sr == SR
    y = y * REF_RMS / np.sqrt((y ** 2).mean())
    y = np.pad(y, (0, (FRAMES - 1) * HOP - len(y)))
    m = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP, window="hann"))[1:BINS + 1]
    return np.clip((np.log(np.maximum(m, np.exp(-12.0))) + 5.0) / 7.0, -1, 1)


def figure():
    x1 = call()
    x0 = np.random.default_rng(0).standard_normal(x1.shape)
    path = lambda t: (1 - t) * x0 + t * x1
    c = A.Canvas(W_CM, H_CM)
    ax = c.ax

    def img(a, x, y, w, h, cmap="magma", lim=1.0, ec=A.INK):
        ax.imshow(a, origin="lower", extent=(x, x + w, y + h, y), aspect="auto", cmap=cmap, vmin=-lim, vmax=lim,
                  interpolation="antialiased", zorder=4)
        ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=ec, lw=0.9, zorder=5))

    def txt(x, y, s, bold=False, color=A.MUTED, ha="center", fs=None, **k):
        ax.text(x, y, s, ha=ha, va="center", fontsize=fs or (A.TITLE_FS if bold else A.BODY_FS), color=A.INK if bold else color,
                fontweight="bold" if bold else "normal", zorder=8, **k)

    def slab(cx, cy, h, n):
        w = h * 1.15
        for i in range(n):
            d = 0.06 * ((n - 1) / 2 - i)
            ax.add_patch(Rectangle((cx - w / 2 + d, cy - h / 2 - d), w, h, fc=LIGHT if i == n - 1 else "white", ec=TEAL, lw=0.7, zorder=3 + 0.01 * i))
        ax.add_patch(Circle((cx, cy), 0.09, fc=ORANGE, ec="white", lw=0.5, zorder=6))
        return w / 2 + 0.06 * (n - 1) / 2

    ye, xe, xd = [1.25, 2.95, 4.5, 5.85], [4.05, 4.65, 5.2, 5.65], [10.95, 10.35, 9.8, 9.35]
    iw, ih = 2.25, 1.5
    txt(0.1 + iw / 2, 0.2, r"Eingabe $x_t$", True); txt(W_CM - 0.1 - iw / 2, 0.2, r"Ausgabe $v$", True)
    img(path(T_IN), 0.1, 1.25 - ih / 2, iw, ih)
    img(x1 - x0, W_CM - 0.1 - iw, 1.25 - ih / 2, iw, ih, cmap="RdBu_r", lim=3.0)
    txt(0.1 + iw / 2, 2.2, "1 × 256 × 384"); txt(W_CM - 0.1 - iw / 2, 2.2, "1 × 256 × 384")
    txt(0.1 + iw / 2, 2.52, "Rauschen + Ruf"); txt(W_CM - 0.1 - iw / 2, 2.52, "Richtung zum Ruf")
    hw = []
    for (ch, res, h, n), y, a, b in zip(LEVELS, ye, xe, xd):
        e = slab(a, y, h, n); slab(b, y, h, n); hw.append(e)
        for x, ha, s in ((a - e - 0.12, "right", 2), (b + e + 0.12, "left", 3)):
            if y == ye[0]:
                continue
            txt(x, y - 0.15, f"{ch} Kanäle", ha=ha, color=A.INK); txt(x, y + 0.17, res, ha=ha)
    txt(xe[0], 0.2, "48 Kanäle, 128 × 192", color=A.INK); txt(xd[0], 0.2, "48 Kanäle, 128 × 192", color=A.INK)
    # skips
    for i in range(3):
        c.arrow([(xe[i] + hw[i] + 0.08, ye[i]), (xd[i] - hw[i] - 0.08, ye[i])], dashed=True)
    txt(7.5, ye[0] - 0.2, "Skip-Verbindung"); txt(7.5, ye[0] + 0.22, "überträgt feine Details")
    txt(7.5, ye[1] - 0.2, "Skip"); txt(7.5, ye[2] - 0.2, "Skip")
    ys = 5.14                                                    # lowest level: around the bottleneck
    c.arrow([(xe[3] + 0.38, ye[3] - 0.5), (xe[3] + 0.38, ys), (xd[3] - 0.25, ys), (xd[3] - 0.25, ye[3] - 0.3)], dashed=True)
    txt(7.5, ys - 0.17, "Skip")
    # down and up
    for i in range(3):
        y0, y1 = ye[i] + LEVELS[i][2] / 2 + 0.14, ye[i + 1] - LEVELS[i + 1][2] / 2 - 0.06 * (LEVELS[i + 1][3] - 1) / 2 - 0.06
        c.arrow([(xe[i + 1], y0), (xe[i + 1], y1)]); c.arrow([(xd[i + 1], y1), (xd[i + 1], y0)])
    c.arrow([(0.1 + iw + 0.05, 1.25), (xe[0] - hw[0] - 0.05, 1.25)])
    c.arrow([(xd[0] + hw[0] + 0.05, 1.25), (W_CM - 0.1 - iw - 0.05, 1.25)])
    # bottleneck
    c.box(6.5, ye[3] - 0.5, 2.0, 1.0, "Mitte", ["mit Attention"])
    ax.add_patch(Circle((6.72, ye[3] - 0.28), 0.09, fc=ORANGE, ec="white", lw=0.5, zorder=6))
    c.arrow([(xe[3] + hw[3] + 0.03, ye[3]), (6.5, ye[3])]); c.arrow([(8.5, ye[3]), (xd[3] - hw[3] - 0.03, ye[3])])
    # condition
    face = dict(fc="white", ec=ORANGE, lw=0.9)
    ax.add_patch(Rectangle((0.1, 3.45), 2.55, 2.65, zorder=2, **face))
    txt(1.375, 3.72, "Bedingung", True)
    for i, s in enumerate(("Zeit $t$", "Art", "Ruftyp", "Dauer", "Stimme")):
        ax.add_patch(Circle((0.42, 4.12 + 0.33 * i), 0.055, fc=A.SUB, ec="none", zorder=5)); txt(0.6, 4.12 + 0.33 * i, s, ha="left")
    v = np.random.default_rng(3).uniform(0.15, 1, 8)
    for i, a in enumerate(v):
        ax.add_patch(Rectangle((2.05, 4.0 + 0.19 * i), 0.22, 0.19, fc=ORANGE, alpha=a, ec="white", lw=0.4, zorder=4))
    ax.add_patch(FancyArrowPatch((1.5, 4.76), (1.98, 4.76), arrowstyle="-|>", mutation_scale=6, shrinkA=0, shrinkB=0, color=A.SUB, lw=0.8, zorder=4))
    txt(1.375, 5.87, "Vektor mit 256 Werten", fs=6.5)
    # right legend
    xl = 12.45
    txt(xl, 3.72, "Legende", True, ha="left")
    ax.add_patch(Circle((xl + 0.12, 4.15), 0.09, fc=ORANGE, ec="none", zorder=5)); txt(xl + 0.35, 4.15, "Bedingung wirkt", ha="left")
    txt(xl + 0.35, 4.45, "(FiLM)", ha="left")
    txt(xl, 4.85, "links: 2 Residual-", ha="left"); txt(xl, 5.13, "blöcke je Ebene,", ha="left"); txt(xl, 5.41, "rechts: 3", ha="left")
    txt(xl, 5.81, "ab: Faltung, Schritt 2", ha="left", fs=6.5); txt(xl, 6.09, "auf: Upsampling × 2", ha="left", fs=6.5)
    # path strip
    ax.plot([0.1, W_CM - 0.1], [6.75, 6.75], color=A.GRID, lw=0.8)
    txt(0.1, 7.05, "Vom Rauschen zum Ruf (Pfad im Training, echter Ruf)", True, ha="left")
    n, w, h = 5, 2.3, 1.5
    xs = np.linspace(0.1, W_CM - 0.1 - w, n)
    for i, (x, t) in enumerate(zip(xs, np.linspace(0, 1, n))):
        img(path(t), x, 7.35, w, h)
        lab = f"$t$ = {t:g}".replace(".", ",") + {0: ", Rauschen", 1: ", Ruf"}.get(t, "")
        txt(x + w / 2, 9.07, lab)
        if i < n - 1:
            c.arrow([(x + w + 0.06, 8.1), (xs[i + 1] - 0.06, 8.1)]); 
            txt((x + w + xs[i + 1]) / 2, 7.85, "$v$")
    txt(0.1, 9.5, "Das U-Net gibt zu jedem Zwischenstand die Geschwindigkeit $v$ an. Beim Erzeugen führen 50 kleine Schritte zum Ruf.", ha="left")
    txt(0.1, 9.85, "Spektrogramme: waagerecht 1,5 s, senkrecht 62,5 Hz bis 16 kHz. 17,06 Mio. Parameter.", ha="left")
    ax.set_xlim(0, W_CM); ax.set_ylim(H_CM, 0)
    c.fig.canvas.draw(); c.check_fit()
    return c.fig


if __name__ == "__main__":
    A.setup_mpl()
    fig = figure()
    fig.savefig(OUT, dpi=300)
    plt.close(fig)
    print("wrote", OUT)

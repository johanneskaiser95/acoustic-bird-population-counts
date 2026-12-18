#!/usr/bin/env python3
"""Figure in sec:ec-design (fig:ec-arms): how arms A, B, C and D build the counter's training pool from real calls
and their generated twins, and what stays the same.

Taken over from bird_population/arbeiten/thesis/abbildungen/drawio/export/mix_Overview and the synthaug part of
data_gen_BlockDiagrams (draw.io pages of the old repo). Changed: drawn with matplotlib in the style of
make_aria_detector.py and cut down to what sec:ec-design states; the separator and scorer parts of the old page
belong to approaches the thesis does not report.
Facts: approaches/mix/synthaug_new/arms.py (docstring: A, B, C), pools.py write_arms (B swaps half the positions,
fixed seed), build.py check() (same backgrounds, interferers, counts per clip in A, B, C).
Arm D (thesis_writeup/data_gen/zaehler_variante_d.py): real calls plus all twins; its training clips are drawn anew.

Writes chapter_6_experiments/twin_arms.pdf (English) and twin_arms_de.pdf (German).

    .venv/bin/python writings/thesis/figures/scripts/make_twin_arms.py [--lang en|de|both]
"""
from __future__ import annotations
import argparse
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, PathPatch, Polygon
from matplotlib.path import Path as MPath
import make_aria_detector as A

OUT_DIR = A.HERE.parent / "images"
NAME = "twin_arms"
W_CM = 15.0
N = 6                                                        # call positions per row (illustration only)
B_HALF = [1, 0, 0, 1, 1, 0]                                  # illustration only: which positions B swaps
PINK, PINK_D = "#E98BA4", "#B4506C"                          # real call: flamingo body, legs
ROB, ROB_E = "#D3DBE0", "#35424A"                            # generated call: robot plates, lines
A.KIND["gen"] = ("#E3E8EC", A.SUB, "-", 0.7)                 # box of the twins; pink stays with the real calls
PTCM = 72 / 2.54

TXT = {
    "en": dict(
        real=("Real training calls", ["the original call pool"]),
        twin=("Generated counterparts (twins)", ["one generated call per real call,", "with its call type, duration and voice"]),
        a=("Arm A", ["every position real"]), b=("Arm B", ["half real, half generated"]), c=("Arm C", ["every position generated"]), d=("Arm D", ["real plus generated"]),
        mix=("Unchanged clip recipe", ["same backgrounds, interferers, gains and positions in A, B and C (D: drawn anew);",
                                       "same number of clips, validation clips real and identical"]),
        cnt=("Counter (CRNN)", ["flamingo: 10 seeds", "per arm"]),
        pipe=("Ablation pipeline", ["calls per clip, upper tail,", "rate per bird"]),
        err=("Population error", ["MAE dev-LOO and eval"]),
        key_r="real call", key_g="generated call",
    ),
    "de": dict(
        real=("Echte Trainingsrufe", ["der ursprüngliche Rufpool"]),
        twin=("Erzeugte Gegenstücke (Zwillinge)", ["ein erzeugter Ruf je echtem Ruf,", "mit dessen Ruftyp, Dauer und Stimme"]),
        a=("Variante A", ["jede Position echt"]), b=("Variante B", ["halb echt, halb erzeugt"]),
        c=("Variante C", ["jede Position erzeugt"]), d=("Variante D", ["echt und zusätzlich erzeugt"]),
        mix=("Unverändertes Mischprogramm", ["dieselben Hintergründe, Störrufe, Pegel und Positionen in A, B und C (D: neu gezogen);",
                                             "gleiche Clipzahl, Validierungsclips echt und identisch"]),
        cnt=("Zähler (CRNN)", ["Flamingo: 10 Seeds", "je Variante"]),
        pipe=("Pipeline der Ablation", ["Rufzahl pro Clip, oberer Rand,", "Rate pro Tier"]),
        err=("Bestandsfehler", ["MAE dev-LOO und eval"]),
        key_r="echter Ruf", key_g="erzeugter Ruf",
    ),
}


def _tf(x, y, h):
    """icon space (u to the right, v up, feet at v = 0, height 1) -> canvas cm (y down)"""
    return lambda u, v: (x + u * h, y - v * h)


def flamingo(ax, x, y, h, z=4):
    """real call: filled silhouette, S-shaped neck, one leg bent; feet at (x, y), h cm high"""
    P, lw = _tf(x, y, h), lambda f: f * h * PTCM
    kw = dict(color=PINK_D, solid_capstyle="round", solid_joinstyle="round", zorder=z)
    ax.plot(*zip(P(-0.03, 0.44), P(-0.03, 0.0), P(0.07, 0.0)), lw=lw(0.032), **kw)
    ax.plot(*zip(P(0.05, 0.44), P(0.15, 0.25), P(0.02, 0.17)), lw=lw(0.032), **kw)
    neck = MPath([P(0.13, 0.57), P(0.25, 0.55), P(0.36, 0.66), P(0.26, 0.74), P(0.14, 0.83), P(0.09, 0.93),
                  P(0.21, 0.945)], [MPath.MOVETO] + [MPath.CURVE4] * 6)
    ax.add_patch(PathPatch(neck, fc="none", ec=PINK, lw=lw(0.075), capstyle="round", zorder=z))
    ax.add_patch(Polygon([P(-0.14, 0.60), P(-0.30, 0.50), P(-0.12, 0.45)], fc=PINK, ec="none", zorder=z))
    ax.add_patch(Ellipse(P(0.0, 0.53), 0.42 * h, 0.25 * h, angle=8, fc=PINK, ec="none", zorder=z))
    ax.add_patch(Circle(P(0.22, 0.94), 0.058 * h, fc=PINK, ec="none", zorder=z))
    ax.add_patch(Polygon([P(0.25, 0.985), P(0.36, 0.95), P(0.375, 0.84), P(0.32, 0.895), P(0.25, 0.90)],
                         fc=PINK, ec="none", zorder=z))
    ax.add_patch(Polygon([P(0.36, 0.95), P(0.375, 0.84), P(0.32, 0.895)], fc=A.INK, ec="none", zorder=z + 1))


def robot(ax, x, y, h, z=4):
    """generated call: the flamingo's pose from plates, straight links and joints, with an antenna"""
    P, lw = _tf(x, y, h), lambda f: f * h * PTCM
    kw = dict(color=ROB_E, solid_capstyle="butt", solid_joinstyle="miter", zorder=z)
    e = dict(fc=ROB, ec=ROB_E, lw=lw(0.03), joinstyle="miter", zorder=z + 1)
    ax.plot(*zip(P(-0.05, 0.42), P(-0.05, 0.03)), lw=lw(0.034), **kw)
    ax.plot(*zip(P(0.07, 0.42), P(0.17, 0.25), P(0.03, 0.17)), lw=lw(0.034), **kw)
    ax.plot(*zip(P(0.12, 0.60), P(0.29, 0.68), P(0.16, 0.76), P(0.20, 0.82)), lw=lw(0.034), **kw)
    ax.plot(*zip(P(0.21, 0.95), P(0.21, 1.03)), lw=lw(0.026), **kw)

    def rect(u0, v0, u1, v1, **k):
        ax.add_patch(Polygon([P(u0, v0), P(u1, v0), P(u1, v1), P(u0, v1)], **{**e, **k}))

    rect(-0.12, 0.0, 0.06, 0.035, fc=ROB_E)                  # foot
    rect(-0.31, 0.50, -0.22, 0.58)                           # tail plate
    rect(-0.22, 0.41, 0.20, 0.64)                            # body
    rect(0.12, 0.80, 0.30, 0.97)                             # head
    ax.add_patch(Polygon([P(0.30, 0.94), P(0.41, 0.94), P(0.41, 0.79), P(0.36, 0.79), P(0.36, 0.875),
                          P(0.30, 0.875)], **{**e, "fc": ROB_E}))                             # bent beak
    for u, v in ((0.17, 0.25), (0.29, 0.68)):                # joints
        ax.add_patch(Circle(P(u, v), 0.032 * h, fc="white", ec=ROB_E, lw=lw(0.02), zorder=z + 2))
    ax.add_patch(Circle(P(0.21, 1.04), 0.03 * h, fc=ROB_E, ec="none", zorder=z + 2))          # antenna tip
    ax.add_patch(Circle(P(0.215, 0.89), 0.03 * h, fc=ROB_E, ec="none", zorder=z + 2))         # eye


def row(c, xc, y, pattern, h, pitch):
    """one row of call positions, feet on y: flamingo = real, robot = twin (illustration of the arm's pool)"""
    for i, g in enumerate(pattern):
        (robot if g else flamingo)(c.ax, xc + (i - (len(pattern) - 1) / 2) * pitch - 0.03 * h, y, h)


def figure(lang: str):
    t = TXT[lang]
    aw, ax_ = 3.55, (0.1, 3.85, 7.6, 11.35)                  # order A, B, D, C: the two mixed arms sit between the pools
    pitch = (aw - 0.25) / N
    h = pitch / 0.76                                         # icon height; an icon is about 0.72 h wide
    rh = 1.07 * h                                            # row height with the antenna
    th, bh = 1.3 * A.TITLE_FS * A.PT, 1.3 * A.BODY_FS * A.PT
    blank = int(-(-(2 * rh + 0.16) // bh))                   # blank lines that keep the text above D's two rows
    ah = 0.3 + th + bh * (1 + blank)                         # height of an arm box
    y_top, h_top = 0.1, 1.4
    y_arm = y_top + h_top + 0.65
    y_mix = y_arm + ah + 0.6
    y_bot = y_mix + 1.15 + 0.6
    ky = y_bot + 1.15 + 0.3                                  # key
    c = A.Canvas(W_CM, ky + 0.62)
    c.box(0.1, y_top, 6.8, h_top, *t["real"], kind="io")
    c.box(8.1, y_top, 6.8, h_top, *t["twin"], kind="gen")
    flamingo(c.ax, 0.72, y_top + h_top - 0.16, 1.02)
    robot(c.ax, 8.6, y_top + h_top - 0.16, 1.02)
    yb = y_arm + ah - 0.14                                   # feet of the lower row
    for x, k, pat in zip(ax_, "abdc", ([0] * N, B_HALF, None, [1] * N)):
        c.box(x, y_arm, aw, ah, t[k][0], t[k][1] + [""] * blank, kind="io")
        if pat is None:                                      # D: the whole real pool and all twins, twice the calls
            row(c, x + aw / 2, yb - rh - 0.06, [0] * N, h, pitch); row(c, x + aw / 2, yb, [1] * N, h, pitch)
        else:
            row(c, x + aw / 2, yb - (rh + 0.06) / 2, pat, h, pitch)
    # real pool -> A, B, D; twins -> B, D, C
    y0 = y_top + h_top
    c.arrow([(1.875, y0), (1.875, y_arm)])
    c.arrow([(5.0, y0), (5.0, y_arm)])
    c.arrow([(6.3, y0), (6.3, y0 + 0.25), (8.5, y0 + 0.25), (8.5, y_arm)])
    c.arrow([(8.7, y0), (8.7, y0 + 0.45), (6.5, y0 + 0.45), (6.5, y_arm)])
    c.arrow([(10.0, y0), (10.0, y_arm)])
    c.arrow([(13.125, y0), (13.125, y_arm)])
    c.box(0.1, y_mix, 14.8, 1.15, *t["mix"])
    for x in ax_:
        c.arrow([(x + aw / 2, y_arm + ah), (x + aw / 2, y_mix)])
    bw, bx = 4.6, (0.1, 5.2, 10.3)
    c.box(bx[0], y_bot, bw, 1.15, *t["cnt"])
    c.box(bx[1], y_bot, bw, 1.15, *t["pipe"])
    c.box(bx[2], y_bot, bw, 1.15, *t["err"], kind="io")
    c.arrow([(bx[0] + bw / 2, y_mix + 1.15), (bx[0] + bw / 2, y_bot)])
    c.arrow([(bx[0] + bw, y_bot + 0.57), (bx[1], y_bot + 0.57)])
    c.arrow([(bx[1] + bw, y_bot + 0.57), (bx[2], y_bot + 0.57)])
    for i, (icon, lab) in enumerate(((flamingo, t["key_r"]), (robot, t["key_g"]))):
        x0 = 0.3 + i * 3.0
        icon(c.ax, x0, ky + 0.52, 0.48)
        c.ax.text(x0 + 0.35, ky + 0.28, lab, ha="left", va="center", fontsize=A.BODY_FS, color=A.MUTED)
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

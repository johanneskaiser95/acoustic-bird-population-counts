#!/usr/bin/env python3
"""Figure in sec:ablation (fig:ea-switches): the four switches of the ablation along the three stages.

Taken over from bird_population/arbeiten/thesis/abbildungen/drawio/scripts/diagram_ablation.py, which built
the block diagram as a draw.io page together with tables of errors and effects. Changed: drawn with matplotlib
instead of draw.io, only the block diagram is kept (the errors are in the tables of the section), the flow runs
top-down so that the settings fit as written in tab:ea-switches, and the stages are those of
sec:common-structure. `plain` sits in stage 2 because the flock factor and the bouts belong to the feature
extraction of the baseline (sec:bl-features) and the ablation applies them there (approaches/ablation/s2_aviary.py).

Writes chapter_6_experiments/ablation_switches.pdf (English) and ablation_switches_de.pdf (German).

    .venv/bin/python writings/thesis/figures/scripts/make_ablation_switches.py [--lang en|de|both]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent                       # writings/thesis/figures/scripts
OUT_DIR = HERE.parent / "images"
NAME = "ablation_switches"

CM = 1 / 2.54
W_CM, H_CM = 15.0, 11.0                                      # text block width; height of the drawing
INK, MUTED, SUB, GRID = "#15201B", "#44524C", "#6B7A74", "#D4DDD9"
FILL = "#E8EEEB"                                              # baseline setting (as on the old block diagrams)
ACCENT, ACCENT_FILL = "#C2306A", "#FBEFF4"                    # changed setting
PT = 2.54 / 72                                                # one point in cm
TITLE_FS, BODY_FS = 8, 7

# Settings as in tab:ea-switches of both thesis versions; German follows memory_kontext/fachbegriffe_de.md.
TXT = {
    "en": dict(
        clips="Clips of one aviary", off="off (baseline)", on="on",
        stages=(("Stage 1", "clip signal"), ("Stage 2", "aggregation"), ("Stage 3", "estimator")),
        after=("one value per clip", "one feature per aviary and target species"),
        switches=(
            ("crnn", ["ARIA: sum of the confidences of the", "target species per segment"],
             ["counter: number of calls per clip;", "statistic per counter seed, then the",
              "median over the seeds 0 to 2"]),
            ("tail", ["mean over time", "(for ARIA the CWR)"],
             ["upper tail: 99% quantile (p99) for", "flamingo and quelea, mean of the",
              "upper 1% of the clips for the ibis"]),
            ("days", ["statistic over the whole aviary"],
             ["statistic per recording day,", "then the mean over the days"]),
            ("plain", ["flamingo: feature × flock factor;", "ibis: bouts are counted", "instead of the signal"],
             ["the signal without correction", "(no effect for the quelea)"]),
        ),
        est=("Rate per bird", [r"$\hat{N} = f\,/\,k$, one parameter, no switch"]),
        calib=("2–4 development aviaries", "with known $N$"),
        out="Number of birds",
        note=("All switches off: the baseline; 2⁴ = 16 combinations per species. Reference system: flamingo "
              "crnn+tail+plain,\nibis all four switches, quelea no switch."),
    ),
    "de": dict(
        clips="Clips einer Voliere", off="aus (Baseline)", on="an",
        stages=(("Stufe 1", "Clip-Signal"), ("Stufe 2", "Aggregation"), ("Stufe 3", "Schätzer")),
        after=("ein Wert pro Clip", "ein Merkmal pro Voliere und Zielart"),
        switches=(
            ("crnn", ["ARIA: Summe der Konfidenzen der", "Zielart pro Segment"],
             ["Zähler: Anzahl der Rufe pro Clip;", "Statistik je Zähler-Seed, dann der",
              "Median über die Seeds 0 bis 2"]),
            ("tail", ["Mittel über die Zeit", "(bei ARIA die CWR)"],
             ["oberer Rand: 99-%-Quantil (p99) für", "Flamingo und Blutschnabelweber, Mittel",
              "der oberen 1\u2009% der Clips für den Ibis"]),
            ("days", ["Statistik über die ganze Voliere"],
             ["Statistik pro Aufnahmetag,", "dann das Mittel über die Tage"]),
            ("plain", ["Flamingo: Merkmal × Flock-Faktor;", "Ibis: statt des Signals", "werden Bouts gezählt"],
             ["das Signal ohne Korrektur", "(beim Blutschnabelweber ohne Wirkung)"]),
        ),
        est=("Rate pro Tier", [r"$\hat{N} = f\,/\,k$, ein Parameter, kein Schalter"]),
        calib=("2–4 Entwicklungsvolieren", "mit bekanntem $N$"),
        out="Zahl der Tiere",
        note=("Alle Schalter aus: die Baseline; 2⁴ = 16 Kombinationen je Art. Vorgeschlagenes System: Flamingo "
              "crnn+tail+plain,\nIbis alle vier Schalter, Blutschnabelweber kein Schalter."),
    ),
}

KIND = {  # face, edge, linewidth
    "io": ("white", INK, 0.9),
    "off": (FILL, SUB, 0.7),
    "on": (ACCENT_FILL, ACCENT, 0.9),
    "est": (FILL, SUB, 0.7),
    "switch": ("white", INK, 0.9),
}


def setup_mpl():
    # The old figures used Arimo; Arial has the same metrics. Math in the same face.
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arimo", "Arial", "DejaVu Sans"],
        "font.monospace": ["Cousine", "DejaVu Sans Mono"], "mathtext.fontset": "custom",
        "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
        "font.size": 8, "text.color": INK, "pdf.fonttype": 42,
    })


class Canvas:
    """Axes in cm with y pointing down; remembers every box with its texts for the fit check."""

    def __init__(self, w, h):
        self.fig = plt.figure(figsize=(w * CM, h * CM))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(h, 0)
        self.ax.set_axis_off()
        self.boxes = []

    def box(self, x, y, w, h, title=None, lines=(), kind="off", rounding=0.12, mono=False):
        face, edge, lw = KIND[kind]
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}", fc=face, ec=edge,
                           lw=lw, zorder=2)
        self.ax.add_patch(p)
        th = 1.3 * TITLE_FS * PT if title else 0
        bh = 1.3 * BODY_FS * PT
        top = y + h / 2 - (th + bh * len(lines)) / 2
        texts = []
        if title:
            texts.append(self.ax.text(x + w / 2, top + th / 2, title, ha="center", va="center", fontsize=TITLE_FS,
                                      fontweight="bold", family="monospace" if mono else None, zorder=3))
        for i, ln in enumerate(lines):
            texts.append(self.ax.text(x + w / 2, top + th + bh * (i + 0.5), ln, ha="center", va="center",
                                      fontsize=BODY_FS, color=INK if not title else MUTED, zorder=3))
        self.boxes.append((p, texts))
        return p

    def arrow(self, a, b, head=True):
        self.ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>" if head else "-", mutation_scale=7, shrinkA=0,
                                          shrinkB=0, color=SUB, lw=0.8, zorder=1))

    def check_fit(self, margin_px=2):
        """Fail if a text sticks out of its box or two boxes overlap."""
        r = self.fig.canvas.get_renderer()
        ext = [p.get_window_extent(r) for p, _ in self.boxes]
        for (p, texts), e in zip(self.boxes, ext):
            for t in texts:
                b = t.get_window_extent(r)
                assert (b.x0 >= e.x0 + margin_px and b.x1 <= e.x1 - margin_px and b.y0 >= e.y0
                        and b.y1 <= e.y1), f"text does not fit: {t.get_text()!r}"
        for i in range(len(ext)):
            for j in range(i + 1, len(ext)):
                assert not ext[i].overlaps(ext[j]), "boxes overlap"
        fb = self.fig.bbox
        for e in ext:
            assert e.x0 >= 0 and e.x1 <= fb.x1 and e.y0 >= 0 and e.y1 <= fb.y1, "box clipped"


def figure(lang: str):
    t = TXT[lang]
    c, ax = Canvas(W_CM, H_CM), None
    ax = c.ax
    X = 8.2                                                    # flow axis through the switches
    off_x, off_w = 2.45, 4.6
    on_x, on_w = 9.35, 5.6
    sw_w, sw_h, row_h = 1.3, 0.5, 1.2
    rows = (1.2, 3.0, 4.5, 6.0)                                # top of each switch row: stage 1 | stage 2
    est_y, out_y = 7.8, 9.4

    c.box(X - 1.6, 0.05, 3.2, 0.6, t["clips"], kind="io")
    ax.text(off_x + off_w / 2, 0.95, t["off"], ha="center", va="center", fontsize=TITLE_FS, color=MUTED)
    ax.text(on_x + on_w / 2, 0.95, t["on"], ha="center", va="center", fontsize=TITLE_FS, color=ACCENT)
    prev = 0.65
    for (name, off, on), y in zip(t["switches"], rows):
        cy = y + row_h / 2
        c.box(off_x, y, off_w, row_h, lines=off, kind="off")
        c.box(on_x, y, on_w, row_h, lines=on, kind="on")
        c.box(X - sw_w / 2, cy - sw_h / 2, sw_w, sw_h, name, kind="switch", rounding=0.25, mono=True)
        c.arrow((X - sw_w / 2, cy), (off_x + off_w, cy), head=False)
        c.arrow((X + sw_w / 2, cy), (on_x, cy), head=False)
        c.arrow((X, prev), (X, cy - sw_h / 2))
        prev = cy + sw_h / 2
    # stage 3: the estimator is the same in all cells; calibration enters from the side
    c.box(X - 2.9, est_y, 5.8, row_h, *t["est"], kind="est")
    c.arrow((X, prev), (X, est_y))
    c.box(on_x + 2.2, est_y + 0.15, on_w - 2.2, row_h - 0.3, lines=list(t["calib"]), kind="io")
    c.arrow((on_x + 2.2, est_y + row_h / 2), (X + 2.9, est_y + row_h / 2))
    c.box(X - 1.6, out_y, 3.2, 0.6, t["out"] + r" $\hat{N}$", kind="io")
    c.arrow((X, est_y + row_h), (X, out_y))
    # what passes between the stages (as in fig:m-stages)
    for txt, y in zip(t["after"], (rows[1] - 0.3, est_y - 0.3)):
        ax.text(X + 0.15, y, txt, ha="left", va="center", fontsize=BODY_FS, color=MUTED, style="italic")
    # stage brackets on the left
    spans = ((rows[0], rows[0] + row_h), (rows[1], rows[3] + row_h), (est_y, est_y + row_h))
    for (head, sub), (y0, y1) in zip(t["stages"], spans):
        ax.plot([2.15, 2.15], [y0, y1], color=SUB, lw=0.8, solid_capstyle="butt")
        ym = (y0 + y1) / 2
        ax.text(0.05, ym - 0.18, head, ha="left", va="center", fontsize=TITLE_FS, fontweight="bold")
        ax.text(0.05, ym + 0.18, sub, ha="left", va="center", fontsize=TITLE_FS, color=MUTED)
    ax.text(0.05, 10.3, t["note"], ha="left", va="top", fontsize=BODY_FS, color=MUTED, linespacing=1.35)
    c.fig.canvas.draw()
    c.check_fit()
    return c.fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", choices=("en", "de", "both"), default="de")
    a = ap.parse_args()
    setup_mpl()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for lang in ("en", "de") if a.lang == "both" else (a.lang,):
        fig = figure(lang)
        out = OUT_DIR / f"{NAME}{'_de' if lang == 'de' else ''}.pdf"
        fig.savefig(out)
        plt.close(fig)
        print("wrote", out)


if __name__ == "__main__":
    main()

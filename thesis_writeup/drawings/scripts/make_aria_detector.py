#!/usr/bin/env python3
"""Figure in sec:detectors (fig:aria-detector): structure of the ARIA detector.

Taken over from bird_population/arbeiten/thesis/abbildungen/drawio/scripts/make_figures.py, function page_aria
(lines 595-656), which built the figure as a draw.io page. Changed: drawn with matplotlib instead of draw.io,
and cut down to what the thesis text states (section on species detectors, sec:bl-detection). Dropped are the
code-level details of the old page (file names, vector sizes, fusion layer sizes, vote weights, consensus
boost), which the text does not mention. Facts checked against aria-inference 0.1.2 (ensemble.py, cli.py,
birdnet_runtime.py) and approaches/baseline/run_baseline.py of the old repo.

Writes chapter_2_fundamentals/aria_detector.pdf (English) and aria_detector_de.pdf (German).

    .venv/bin/python writings/thesis/figures/scripts/make_aria_detector.py [--lang en|de|both]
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
NAME = "aria_detector"

CM = 1 / 2.54
W_CM, H_CM = 15.0, 11.55                                      # text block width; height of the drawing
INK, MUTED, SUB, GRID = "#15201B", "#44524C", "#6B7A74", "#D4DDD9"
FILL = "#E8EEEB"                                              # detector component (as on the old block diagrams)
PT = 2.54 / 72                                                # one point in cm
TITLE_FS, BODY_FS = 8, 7

# One entry per label; German follows memory_kontext/fachbegriffe_de.md.
TXT = {
    "en": dict(
        clip=("Clip (WAV, 48 kHz)", ["analysed in segments of 3 s"]),
        birdnet=("BirdNET", ["classification head for zoo species"]),
        perch=("Perch v2", ["input at 32 kHz"]),
        temp=("Temperature scaling", ["T = 1.8 (default)"]),
        fusion=("Fusion network", ["small network, reads the outputs of both"]),
        v_bn=("BirdNET vote", ["confidence ≥ minimum confidence"]),
        v_fu=("Fusion vote", ["confidence ≥ minimum confidence"]),
        v_pe=("Perch vote", ["only with a species list:", "softmax over the listed species"]),
        vote=("Weighted vote", ["predictions for species not on the species list are removed first",
                                "at most 3 species per segment",
                                "confidence = largest confidence that one of the three models gave to the species"]),
        table=("Detection table per aviary", ["one row per clip and detected species",
                                              "confidence between 0 and 1"]),
        note=("Dashed: only with a species list. The rebuild runs ARIA with a minimum confidence of 0.05 "
              "and without\na species list, so the Perch vote stays empty."),
    ),
    "de": dict(
        clip=("Clip (WAV, 48 kHz)", ["in Segmenten von 3 s analysiert"]),
        birdnet=("BirdNET", ["Klassifikationskopf für Zooarten"]),
        perch=("Perch v2", ["Eingabe bei 32 kHz"]),
        temp=("Temperaturskalierung", ["T = 1,8 (Voreinstellung)"]),
        fusion=("Fusionsnetz", ["kleines Netz, liest die Ausgaben beider"]),
        v_bn=("BirdNET-Stimme", ["Konfidenz ≥ Mindestkonfidenz"]),
        v_fu=("Fusions-Stimme", ["Konfidenz ≥ Mindestkonfidenz"]),
        v_pe=("Perch-Stimme", ["nur mit Artenliste:", "Softmax über die gelisteten Arten"]),
        vote=("Gewichtete Abstimmung", ["Vorhersagen für Arten außerhalb der Artenliste werden vorher entfernt",
                                        "höchstens 3 Arten pro Segment",
                                        "Konfidenz = größte Konfidenz, die eines der drei Modelle der Art gab"]),
        table=("Detektionstabelle pro Voliere", ["eine Zeile pro Clip und erkannter Art",
                                                 "Konfidenz zwischen 0 und 1"]),
        note=("Gestrichelt: nur mit Artenliste. Der Nachbau führt ARIA mit einer Mindestkonfidenz von 0,05 und "
              "ohne\nArtenliste aus; die Perch-Stimme bleibt daher leer."),
    ),
}

KIND = {  # face, edge, linestyle, linewidth
    "io": ("white", INK, "-", 0.9),
    "comp": (FILL, SUB, "-", 0.7),
    "opt": ("white", SUB, (0, (3, 2)), 0.8),
}


def setup_mpl():
    # The old figures used Arimo; Arial has the same metrics.
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arimo", "Arial", "DejaVu Sans"],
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

    def box(self, x, y, w, h, title, lines=(), kind="comp"):
        face, edge, ls, lw = KIND[kind]
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=face, ec=edge,
                           ls=ls, lw=lw, zorder=2)
        self.ax.add_patch(p)
        th, bh = 1.3 * TITLE_FS * PT, 1.3 * BODY_FS * PT
        top = y + h / 2 - (th + bh * len(lines)) / 2
        texts = [self.ax.text(x + w / 2, top + th / 2, title, ha="center", va="center", fontsize=TITLE_FS,
                              fontweight="bold", zorder=3)]
        for i, ln in enumerate(lines):
            texts.append(self.ax.text(x + w / 2, top + th + bh * (i + 0.5), ln, ha="center", va="center",
                                      fontsize=BODY_FS, color=MUTED, zorder=3))
        self.boxes.append((p, texts))
        return p

    def arrow(self, pts, dashed=False):
        """Polyline through pts (cm); arrow head on the last segment."""
        kw = dict(color=SUB, lw=0.8, ls=(0, (3, 2)) if dashed else "-")
        for a, b in zip(pts[:-2], pts[1:-1]):
            self.ax.plot([a[0], b[0]], [a[1], b[1]], solid_capstyle="butt", zorder=1, **kw)
        self.ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7, shrinkA=0,
                                          shrinkB=0, zorder=1, **kw))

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
    c = Canvas(W_CM, H_CM)
    lx, rx, mx = 4.0, 11.0, 7.5                                # column centres: BirdNET, Perch, fusion
    c.box(3.0, 0.05, 9.0, 1.0, *t["clip"], kind="io")
    c.box(lx - 3.0, 1.5, 6.0, 0.95, *t["birdnet"])
    c.box(rx - 3.0, 1.5, 6.0, 0.95, *t["perch"])
    c.box(lx - 3.0, 2.9, 6.0, 0.95, *t["temp"])
    c.box(mx - 3.2, 4.3, 6.4, 0.95, *t["fusion"])
    vx, vw = (2.5, 7.5, 12.5), 4.6                             # vote boxes
    c.box(vx[0] - vw / 2, 5.7, vw, 1.2, *t["v_bn"])
    c.box(vx[1] - vw / 2, 5.7, vw, 1.2, *t["v_fu"])
    c.box(vx[2] - vw / 2, 5.7, vw, 1.2, *t["v_pe"], kind="opt")
    c.box(0.2, 7.35, 14.6, 1.45, *t["vote"])
    c.box(3.0, 9.25, 9.0, 1.15, *t["table"], kind="io")
    c.arrow([(lx, 1.05), (lx, 1.5)])
    c.arrow([(rx, 1.05), (rx, 1.5)])
    c.arrow([(lx, 2.45), (lx, 2.9)])
    c.arrow([(5.5, 3.85), (5.5, 4.3)])                         # BirdNET after temperature -> fusion
    c.arrow([(9.5, 2.45), (9.5, 4.3)])                         # Perch -> fusion
    c.arrow([(vx[0], 3.85), (vx[0], 5.7)])                    # BirdNET -> its vote
    c.arrow([(vx[1], 5.25), (vx[1], 5.7)])
    c.arrow([(vx[2], 2.45), (vx[2], 5.7)], dashed=True)       # Perch votes only with a species list
    for i, x in enumerate(vx):
        c.arrow([(x, 6.9), (x, 7.35)], dashed=i == 2)
    c.arrow([(mx, 8.8), (mx, 9.25)])
    c.ax.text(0.2, 10.7, t["note"], ha="left", va="top", fontsize=BODY_FS, color=MUTED, linespacing=1.35)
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

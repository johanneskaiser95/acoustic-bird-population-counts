#!/usr/bin/env python3
"""Figure in sec:species-to-population (fig:pam-overview): PAM chain in a zoo aviary and why counting is hard.

Taken over from bird_population/arbeiten/thesis/abbildungen/drawio/scripts/make_figures.py, function page_pam
(lines 547-591), which built the figure as a draw.io page (abb_01_pam_overview). Changed: drawn with matplotlib
instead of draw.io, German labels added. Content and numbers as on the old page; the numbers are computed from
the copies under data/ergebnisse and asserted against the values the old page showed.
Copied from bird_sound_analysis/writings/thesis/figures/scripts; only the paths changed.

Writes drawings/images/pam_overview_de.pdf (German; --lang en for pam_overview.pdf).

    python drawings/scripts/make_pam_overview.py [--lang en|de|both]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent                       # drawings/scripts
ROOT = HERE.parents[1]                                        # repo root thesis_writeup
COPIES = ROOT / "data/ergebnisse/bird_sound_analysis/results/00_daten/dateien"
META = COPIES / "data/biodcase2026/metadata"
EVAL_GT = COPIES / "approaches/baseline/repo/eval_ground_truth.csv"
FEAT = COPIES / "approaches/baseline/features/stage2_features_aria.csv"
OUT_DIR = ROOT / "drawings/images"
NAME = "pam_overview"

CM = 1 / 2.54
W_CM, H_CM = 15.0, 11.2
INK, MUTED, SUB = "#15201B", "#44524C", "#6B7A74"
FILL = "#E8EEEB"                                              # baseline component
PT = 2.54 / 72
TITLE_FS, BODY_FS = 8, 7
KIND = {"input": ("white", SUB, 0.7), "baseline": (FILL, SUB, 0.7), "output": ("white", INK, 1.3)}
LANG = "en"


def num(x, d=1) -> str:
    s = f"{x:.{d}f}"
    return s.replace(".", ",") if LANG == "de" else s


def facts() -> dict:
    gt = pd.concat([pd.read_csv(META / "ground_truth.csv"), pd.read_csv(EVAL_GT)])
    ri = pd.concat([pd.read_csv(META / "recording_info.csv"), pd.read_csv(META / "eval_recording_info.csv")])
    fe = pd.read_csv(FEAT)
    fl = fe[fe.species == "Greater flamingo"]
    per = fl.flock_corrected_cwr / fl.ground_truth_count
    tg = gt[gt.is_target == 1]
    n_dev = tg[tg.aviary_id.str.startswith("dev")].groupby("common_name").size()
    ev_fl = tg[(tg.common_name == "Greater flamingo") & tg.aviary_id.str.startswith("eval")]["count"]
    days = ri.set_index("aviary_id").n_days
    sp = gt.groupby("aviary_id").size()
    f = dict(files=(ri.n_files.min() / 1000, ri.n_files.max() / 1000),
             dev_days=(days.filter(like="dev").min(), days.filter(like="dev").max()),
             eval_days=(days.filter(like="eval").min(), days.filter(like="eval").max()),
             per=(per.min(), per.max(), per.max() / per.min()),
             n_dev=(n_dev.min(), n_dev.max()),
             fl_dev=(fl.ground_truth_count.min(), fl.ground_truth_count.max()),
             fl_eval=(ev_fl.min(), ev_fl.max()),
             species=(sp.min(), sp.max()))
    # values shown on the old page (abb_01_pam_overview.png)
    assert (round(f["files"][0], 1), round(f["files"][1], 1)) == (11.9, 64.2)
    assert f["dev_days"] == (2, 3) and f["eval_days"] == (5, 10)
    assert tuple(round(v, 1) for v in f["per"]) == (16.3, 35.0, 2.1)
    assert f["n_dev"] == (2, 4) and f["fl_dev"] == (52, 161) and f["fl_eval"] == (11, 195)
    assert f["species"] == (2, 23)
    return f


def texts(f: dict) -> dict:
    a, b = f["files"]
    p0, p1, pf = f["per"]
    if LANG == "en":
        return dict(
            chain=[("Aviary with recorder", ["known population (zoo)"], "input"),
                   ("Continuous recording", [f"{f['dev_days'][0]}–{f['eval_days'][1]} days per aviary"],
                    "input"),
                   ("Short clips (2.75 s)", [f"approx. {a:.0f}–{b:.0f} k files per aviary"],
                    "input"),
                   ("Detector (clip level)", ["species + confidence per clip"],
                    "baseline"),
                   ("Features (aviary level)", ["CWR, bout rate, fCWR"],
                    "baseline"),
                   ("Number of birds", ["individuals per aviary × target species",
                                f"calibrated on {f['n_dev'][0]}–{f['n_dev'][1]} dev aviaries"], "output")],
            why="Why is counting hard?",
            a="(a) Overlap and chorus", one=("1 bird calls", "→ 1 positive clip"),
            many=("30 birds in chorus", "→ also 1 positive clip"),
            a_txt="Positive clips saturate: calls overlap, the detector\nreports the species once per clip.",
            b="(b) Call rate ≠ abundance",
            b_txt=(f"Estimators of the form rate / k assume a fixed rate k\nper individual. Greater flamingo, dev: "
                   f"fCWR per\nindividual {num(p0)}–{num(p1)} (factor {num(pf)})."),
            c="(c) Few calibration points",
            c_txt=(f"{f['n_dev'][0]}–{f['n_dev'][1]} dev aviaries per target species. Flamingo:\n"
                   f"dev {f['fl_dev'][0]}–{f['fl_dev'][1]}, eval {f['fl_eval'][0]} and {f['fl_eval'][1]} birds\n"
                   "(extrapolation below and above)."),
            d="(d) Other species in the same band",
            d_txt=(f"{f['species'][0]}–{f['species'][1]} species per aviary; their calls overlap the\n"
                   "target species in time and frequency."),
            legend=["Input / file", "Baseline component", "Output"])
    return dict(
        chain=[("Voliere mit Aufnahmegerät", ["bekannter Bestand (Zoo)"], "input"),
               ("Daueraufnahme", [f"{f['dev_days'][0]}–{f['eval_days'][1]} Tage pro Voliere"], "input"),
               ("Kurze Clips (2,75 s)", [f"ca. {a:.0f}–{b:.0f} k Dateien pro Voliere"],
                "input"),
               ("Detektor (Clip-Ebene)", ["Art + Konfidenz pro Clip"],
                "baseline"),
               ("Merkmale (Volieren-Ebene)", ["CWR, Bout-Rate, fCWR"],
                "baseline"),
               ("Anzahl Vögel", ["Individuen pro Voliere × Zielart",
                             f"kalibriert auf {f['n_dev'][0]}–{f['n_dev'][1]} dev-Volieren"], "output")],
        why="Warum ist Zählen schwer?",
        a="(a) Überlappung und Chor", one=("1 Vogel ruft", "→ 1 positiver Clip"),
        many=("30 Vögel im Chor", "→ ebenfalls 1 positiver Clip"),
        a_txt="Positive Clips sättigen: Rufe überlappen, der Detektor\nmeldet die Art einmal pro Clip.",
        b="(b) Rufrate ≠ Abundanz",
        b_txt=(f"Schätzer der Form Rate / k nehmen eine feste Rate k\npro Individuum an. Rosaflamingo, dev: "
               f"fCWR pro\nIndividuum {num(p0)}–{num(p1)} (Faktor {num(pf)})."),
        c="(c) Wenige Kalibrierpunkte",
        c_txt=(f"{f['n_dev'][0]}–{f['n_dev'][1]} dev-Volieren pro Zielart. Rosaflamingo:\n"
               f"dev {f['fl_dev'][0]}–{f['fl_dev'][1]}, eval {f['fl_eval'][0]} und {f['fl_eval'][1]} Tiere\n"
               "(Extrapolation nach unten und oben)."),
        d="(d) Andere Arten im selben Band",
        d_txt=(f"{f['species'][0]}–{f['species'][1]} Arten pro Voliere; ihre Rufe überlagern die\n"
               "Zielart in Zeit und Frequenz."),
        legend=["Eingabe / Datei", "Baseline-Komponente", "Ausgabe"])


def setup_mpl():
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

    def box(self, x, y, w, h, title, lines=(), kind="input", fs=TITLE_FS):
        face, edge, lw = KIND[kind]
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=face, ec=edge, lw=lw,
                           zorder=2)
        self.ax.add_patch(p)
        th, bh = 1.3 * fs * PT, 1.3 * BODY_FS * PT
        top = y + h / 2 - (th + bh * len(lines)) / 2
        out = [self.ax.text(x + w / 2, top + th / 2, title, ha="center", va="center", fontsize=fs,
                            fontweight="bold", zorder=3)]
        for i, ln in enumerate(lines):
            mono = ln.startswith("rec_")
            out.append(self.ax.text(x + w / 2, top + th + bh * (i + 0.5), ln, ha="center", va="center",
                                    fontsize=BODY_FS, color=MUTED, zorder=3,
                                    family="Cousine" if mono else None))
        self.boxes.append((p, out))

    def down(self, x, y0, y1):
        self.ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=7, shrinkA=0,
                                          shrinkB=0, color=SUB, lw=0.8, zorder=1))

    def check_fit(self, extra=(), margin_px=2):
        """Fail if a text sticks out of its box, two boxes overlap, or anything leaves the figure."""
        r = self.fig.canvas.get_renderer()
        ext = [p.get_window_extent(r) for p, _ in self.boxes]
        for (p, txt), e in zip(self.boxes, ext):
            for t in txt:
                b = t.get_window_extent(r)
                assert b.x0 >= e.x0 + margin_px and b.x1 <= e.x1 - margin_px and b.y0 >= e.y0 and b.y1 <= e.y1, \
                    f"text does not fit: {t.get_text()!r}"
        for i in range(len(ext)):
            for j in range(i + 1, len(ext)):
                assert not ext[i].overlaps(ext[j]), "boxes overlap"
        fb = self.fig.bbox
        for t, frame in extra:
            b = t.get_window_extent(r)
            lim = frame.get_window_extent(r) if frame is not None else fb
            assert b.x0 >= lim.x0 and b.x1 <= lim.x1 - margin_px and b.y0 >= lim.y0 and b.y1 <= lim.y1, \
                f"text leaves its frame: {t.get_text()!r}"


def figure(t: dict):
    c = Canvas(W_CM, H_CM)
    ax = c.ax
    # left: processing chain
    lx, lw, bottom = 0.05, 6.2, 10.43                        # bottom fixed: the right panel is laid out against it
    hs = [1.0 if len(lines) < 2 else 1.38 for _, lines, _ in t["chain"]]
    gap = (bottom - 0.05 - sum(hs)) / (len(hs) - 1)
    y = 0.05
    for i, ((title, lines, kind), bh) in enumerate(zip(t["chain"], hs)):
        c.box(lx, y, lw, bh, title, lines, kind)
        if i < len(hs) - 1:
            c.down(lx + lw / 2, y + bh, y + bh + gap)
        y += bh + gap
    # right: why counting is hard
    gx, gw = 6.75, W_CM - 6.75 - 0.05
    frame = FancyBboxPatch((gx, 0.05), gw, bottom - 0.05, boxstyle="round,pad=0,rounding_size=0.15", fc="none",
                           ec=SUB, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.add_patch(frame)
    ix, iw = gx + 0.25, gw - 0.5
    extra = []

    def head(yy, s, fs=8):
        extra.append((ax.text(ix, yy, s, fontsize=fs, fontweight="bold", va="top", color=INK), frame))

    def body(yy, s):
        extra.append((ax.text(ix, yy, s, fontsize=BODY_FS, va="top", color=MUTED, linespacing=1.35), frame))

    head(0.3, t["why"], 8.5)
    head(0.95, t["a"])
    bw = (iw - 0.3) / 2
    c.box(ix, 1.45, bw, 1.0, t["one"][0], [t["one"][1]], "input")
    c.box(ix + bw + 0.3, 1.45, bw, 1.0, t["many"][0], [t["many"][1]], "input")
    body(2.65, t["a_txt"])
    head(4.0, t["b"])
    body(4.45, t["b_txt"])
    head(6.4, t["c"])
    body(6.85, t["c_txt"])
    head(8.8, t["d"])
    body(9.25, t["d_txt"])
    # legend
    ly = bottom + 0.45
    x = lx
    for kind, lab in zip(("input", "baseline", "output"), t["legend"]):
        face, edge, lwd = KIND[kind]
        ax.add_patch(FancyBboxPatch((x, ly - 0.17), 0.75, 0.34, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc=face, ec=edge, lw=lwd))
        tx = ax.text(x + 0.95, ly, lab, va="center", fontsize=BODY_FS, color=INK)
        extra.append((tx, None))
        x += 4.6
    c.check_fit(extra)
    return c.fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--lang", choices=["en", "de", "both"], default="de")
    a = ap.parse_args()
    setup_mpl()
    global LANG
    for LANG in (["en", "de"] if a.lang == "both" else [a.lang]):
        fig = figure(texts(facts()))
        out = OUT_DIR / (f"{NAME}.pdf" if LANG == "en" else f"{NAME}_de.pdf")
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out)
        plt.close(fig)
        print("wrote", out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Figure fig:clip in sec:spektrogramm: a recording is a set of clips; one value per clip, then one value per aviary.

Tiles: six consecutive clips of dev_aviary_5 (flamingo), log-mel as the counter's front end (see make_spektrogramm.py).
The data has no continuous recording, only 2.75 s clips at irregular times; the gaps in the figure show that.
Bars are schematic, not output of any system: their height is the spread of the clip's log-mel level between 600 Hz
and 4 kHz (99th percentile minus median), chosen only so the bars follow what the tiles show.
Clip names encode day and time of day (data README, "Filename convention"). The clips were picked by scanning the first 400 clips of chunk_000 for a varied run.

    ~/projects/birds_counting/.venv/bin/python make_clip_aggregation.py   -> ../images/clip_aggregation_de.pdf
"""
from __future__ import annotations
import re
from pathlib import Path
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "images" / "clip_aggregation_de.pdf"
DIR = Path.home() / "projects/bird_population/data/biodcase2026/dev_aviary_5/chunk_000"
CLIPS = ["rec_d1_00_47_31.wav", "rec_d1_00_47_36.750000.wav", "rec_d1_00_47_40.250000.wav",
         "rec_d1_00_47_47.750000.wav", "rec_d1_00_48_22.500000.wav", "rec_d1_00_48_25.500000.wav"]
SR, N_FFT, HOP, N_MELS, FMIN, FMAX = 32_000, 1024, 320, 128, 50, 12_000
INK, SUB, GRID, FILL = "#15201B", "#6B7A74", "#D4DDD9", "#E8EEEB"
CMAP, DB_RANGE = "magma", 80
CM = 1 / 2.54
W, H = 15.0, 5.0
X0, TW, GAP = 1.3, 1.2, 0.18                        # tiles: left edge, width, gap (cm)
TILE_Y, TILE_H, BAR_Y, BAR_H = 3.1, 1.55, 0.7, 1.6

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arimo", "Arial", "DejaVu Sans"],
                     "font.size": 7, "text.color": INK, "pdf.fonttype": 42})

fb = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX)
band = (librosa.mel_frequencies(n_mels=N_MELS + 2, fmin=FMIN, fmax=FMAX)[1:-1] > 600) & \
       (librosa.mel_frequencies(n_mels=N_MELS + 2, fmin=FMIN, fmax=FMAX)[1:-1] < 4000)
mels, level = [], []
for name in CLIPS:
    y, _ = librosa.load(DIR / name, sr=SR)
    m = 20 * np.log10(np.maximum(fb @ np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)), 1e-5))
    mels.append(m)
    level.append(np.percentile(m[band], 99) - np.median(m[band]))
vmax = max(m.max() for m in mels)
level = np.array(level) / max(level)


def stamp(name: str) -> str:
    day, h, m, s = re.search(r"rec_d(\d+)_(\d+)_(\d+)_([\d.]+)\.wav", name).groups()
    return f"{int(h):02d}:{int(m):02d}:{float(s):05.2f}".replace(".", ",")


fig = plt.figure(figsize=(W * CM, H * CM))
cv = fig.add_axes([0, 0, 1, 1]); cv.set_xlim(0, W); cv.set_ylim(0, H); cv.set_axis_off()


def axes(x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


xs = [X0 + i * (TW + GAP) for i in range(len(CLIPS))]
for x, name, m in zip(xs, CLIPS, mels):
    ax = axes(x, TILE_Y, TW, TILE_H)
    ax.imshow(m, origin="lower", aspect="auto", cmap=CMAP, vmin=vmax - DB_RANGE, vmax=vmax)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.4); s.set_color(SUB)
    cv.text(x + TW / 2, TILE_Y + TILE_H + 0.12, stamp(name), ha="center", va="bottom", fontsize=5.8, color=SUB)
    cv.add_patch(FancyArrowPatch((x + TW / 2, TILE_Y - 0.08), (x + TW / 2, BAR_Y + BAR_H + 0.1),
                                 arrowstyle="-|>", mutation_scale=6, color=SUB, lw=0.5))
end = xs[-1] + TW
cv.text(end + 0.35, TILE_Y + TILE_H / 2, "…", ha="center", va="center", fontsize=10, color=SUB)
cv.text(end + 0.35, BAR_Y + BAR_H / 2, "…", ha="center", va="center", fontsize=10, color=SUB)
cv.text((X0 + end) / 2, 0.08, "Clips einer Voliere mit Uhrzeit an Tag 1", ha="center", va="bottom", fontsize=7.5,
        color=INK)                                   # unter dem Bild wie die Teilbilder von fig:spektrogramm

bx = axes(X0, BAR_Y, end - X0, BAR_H)
bx.bar([x + TW / 2 for x in xs], level, width=TW * 0.55, color=SUB)
bx.set_xlim(X0, end); bx.set_ylim(0, 1.12); bx.set_axis_off()
bx.axhline(0, color=SUB, lw=0.5)
cv.text(X0 - 0.15, TILE_Y + TILE_H / 2, "Clip", ha="right", va="center", fontsize=7, color=INK)
cv.text(X0 - 0.15, BAR_Y + BAR_H / 2, "Clip-\nSignal", ha="right", va="center", fontsize=7, color=INK,
        linespacing=1.1)

bx0 = end + 1.75; bw = W - bx0 - 0.08
cv.add_patch(FancyArrowPatch((end + 0.62, BAR_Y + BAR_H / 2), (bx0 - 0.05, BAR_Y + BAR_H / 2),
                             arrowstyle="-|>", mutation_scale=7, color=INK, lw=0.7))
cv.add_patch(FancyBboxPatch((bx0, BAR_Y + 0.05), bw, BAR_H - 0.1, boxstyle="round,pad=0,rounding_size=0.12",
                            fc=FILL, ec=SUB, lw=0.6))
cx = bx0 + bw / 2
cv.text(cx, BAR_Y + BAR_H - 0.3, "Aggregation", ha="center", va="center", fontsize=7.5, weight="bold")
cv.text(cx, BAR_Y + BAR_H / 2 - 0.25, "alle Clip-Signale\nder Voliere\n→ ein Wert", ha="center", va="center",
        fontsize=7, linespacing=1.15)

fig.savefig(OUT, pad_inches=0)
fig.savefig(OUT.with_suffix(".png"), dpi=170, pad_inches=0)
print(OUT)

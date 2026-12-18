#!/usr/bin/env python3
"""Figure fig:spektrogramm in sec:spektrogramm: from the audio signal to the log-mel spectrogram, one flamingo clip.

(b) uses the STFT of the call generator (bird_population/data_gen/config.py: 32 kHz, n_fft 512, hop 128, log magnitude),
(c) counts the mel band centres per kHz, (c) and (d) use the front end of the call counter (bird_population/approaches/new_approach/crnn.py, Frontend: n_fft 1024,
hop 320, librosa mel filters 128 bands 50-12000 Hz on the magnitude, 20 log10). The z-score of the counter is left out,
it only shifts the colour scale.
Recording: XC1165204, Clément Bruneau, CC BY-NC-SA 4.0 (bird_population/data/synthetic_dev/raw/flamingo/recordings.json);
the 2.75 s window holds three calls (chosen by eye among windows with ARIA confidence > 0.99).

    ~/projects/birds_counting/.venv/bin/python make_spektrogramm.py   -> ../images/spektrogramm_de.pdf
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "images" / "spektrogramm_de.pdf"
WAV = Path.home() / "projects/bird_population/data/synthetic_flamingo/xeno_canto_32k/XC1165204.wav"
START, CLIP, SR = 7.4, 2.75, 32_000
GEN = dict(n_fft=512, hop=128)
CNT = dict(n_fft=1024, hop=320, n_mels=128, fmin=50, fmax=12_000)
INK, SUB, GRID = "#15201B", "#6B7A74", "#D4DDD9"
CMAP, DB_RANGE = "magma", 80
CM = 1 / 2.54

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arimo", "Arial", "DejaVu Sans"],
                     "font.size": 7, "text.color": INK, "axes.labelcolor": INK, "xtick.color": SUB,
                     "ytick.color": SUB, "axes.edgecolor": SUB, "axes.linewidth": 0.5, "pdf.fonttype": 42})


def db(mag: np.ndarray) -> np.ndarray:
    d = 20 * np.log10(np.maximum(mag, 1e-5))
    return d - d.max()


def title(ax, letter: str, text: str):
    ax.text(0.5, -0.36, f"({letter}) {text}", transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=INK)


y, _ = librosa.load(WAV, sr=SR, offset=START, duration=CLIP)
t = np.arange(len(y)) / SR

lin = db(np.abs(librosa.stft(y, n_fft=GEN["n_fft"], hop_length=GEN["hop"], window="hann")))
fb = librosa.filters.mel(sr=SR, n_fft=CNT["n_fft"], n_mels=CNT["n_mels"], fmin=CNT["fmin"], fmax=CNT["fmax"])
mel = db(fb @ np.abs(librosa.stft(y, n_fft=CNT["n_fft"], hop_length=CNT["hop"], window="hann")))
centres = librosa.mel_frequencies(n_mels=CNT["n_mels"] + 2, fmin=CNT["fmin"], fmax=CNT["fmax"])[1:-1]

fig, axs = plt.subplots(2, 2, figsize=(15 * CM, 9.4 * CM))
(a, b), (c, d) = axs

a.plot(t, y / np.abs(y).max(), color=INK, lw=0.3)
a.set_xlim(0, CLIP); a.set_ylim(-1.05, 1.05); a.set_yticks([-1, 0, 1])
a.set_xlabel("Zeit (s)"); a.set_ylabel("Amplitude")
title(a, "a", "Audiosignal")

b.imshow(lin, origin="lower", aspect="auto", cmap=CMAP, vmin=-DB_RANGE, vmax=0, extent=(0, CLIP, 0, SR / 2000))
b.set_xlabel("Zeit (s)"); b.set_ylabel("Frequenz (kHz)")
title(b, "b", "Spektrogramm, lineare Frequenzachse")

counts, _ = np.histogram(centres / 1000, bins=np.arange(0, CNT["fmax"] / 1000 + 1))
c.bar(np.arange(len(counts)) + 0.5, counts, width=0.85, color=INK)
for i, n in enumerate(counts):
    c.text(i + 0.5, n + 0.8, str(n), ha="center", va="bottom", fontsize=6, color=INK)
c.set_xlim(0, CNT["fmax"] / 1000); c.set_ylim(0, counts.max() * 1.18); c.set_xticks(range(0, 13, 2))
c.set_xlabel("Frequenz (kHz)"); c.set_ylabel("Bänder je kHz")
title(c, "c", "Mel-Bänder je kHz")

d.imshow(mel, origin="lower", aspect="auto", cmap=CMAP, vmin=-DB_RANGE, vmax=0,
         extent=(0, CLIP, -0.5, CNT["n_mels"] - 0.5))
ticks = [100, 500, 1000, 2000, 4000, 8000, 12000]
d.set_yticks([np.interp(f, centres, np.arange(CNT["n_mels"])) for f in ticks])
d.set_yticklabels([f"{f / 1000:g}".replace(".", ",") for f in ticks])
d.set_xlabel("Zeit (s)"); d.set_ylabel("Frequenz (kHz)")
title(d, "d", "Log-Mel-Spektrogramm")

comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
for ax in axs.flat:
    ax.xaxis.set_major_formatter(comma)
    if ax is not d:
        ax.yaxis.set_major_formatter(comma)
    ax.tick_params(length=2, width=0.5, pad=1.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(ax in (b, d))
fig.tight_layout(pad=0.3, h_pad=1.6, w_pad=1.2)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
fig.savefig(OUT.with_suffix(".png"), dpi=170, bbox_inches="tight", pad_inches=0.02)
print(OUT)

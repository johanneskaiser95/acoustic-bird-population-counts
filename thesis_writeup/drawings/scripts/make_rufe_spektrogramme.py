#!/usr/bin/env python3
"""Figure fig:rufe-spektrogramme in sec:rufe-erkennung: one real test call per target species and six generated calls.

Calls and mel settings from slide "Hörbeispiele" of writings/presentation/variant_1 (tools/make_assets.py
copies the audio from the compute repos and records recordist and licence in tools/assets.json); here as one figure
with axes instead of clickable tiles. Each field is scaled to its own maximum (80 dB range).

multi_conv and one_each show the generated call nearest to the real one, as on the slides (rufe_auswahl/auswahl.csv).
--paare draws the earlier version with the twins of the real call (audio/abb_6_7), --alle all settings of both generators.

    ~/projects/birds_counting/.venv/bin/python make_rufe_spektrogramme.py [--paare out.pdf | --alle out.pdf]
        -> ../images/rufe_spektrogramme_de.pdf
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import librosa
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / "writings/presentation/variant_1"
PAARE = "--paare" in sys.argv
OUT = next((Path(a) for a in sys.argv[1:] if a.endswith(".pdf")), HERE.parent / "images" / "rufe_spektrogramme_de.pdf")
assert len(sys.argv) != 2 or sys.argv[1].endswith(".pdf"), "Variante nur mit eigenem Ausgabepfad"
MEL = dict(n_fft=1024, hop_length=160, n_mels=128, fmin=50, fmax=12_000)
ARTEN = {"flamingo": "Flamingo", "quelea": "Blutschnabel-\nweber", "hadada": "Ibis"}
SETS = {"echt": ("echt", "Xeno-canto-\nTestruf"), "mc_gl": ("multi_conv", "$g$ = 1\nGriffin-Lim"),
        "mc_vocos": ("multi_conv", "$g$ = 1\nVocos"), "oe_vocos": ("one_each", "$g$ = 2\nVocos"),
        "ms_g2": ("multi_species", "$g$ = 2\nGriffin-Lim"), "tf_ft": ("TangoFlux", "mit\nFine-Tuning"),
        "tf": ("TangoFlux", "ohne\nTraining")}
if "--alle" in sys.argv:
    GL, V = "Griffin-Lim", "Vocos"
    SETS = {"echt": SETS["echt"], **{k: (g, f"$g$ = {n}\n{v}") for k, g, n, v in (
        ("mc_gl", "multi_conv", 1, GL), ("mc_vocos", "multi_conv", 1, V), ("mc_g2_gl", "multi_conv", 2, GL),
        ("mc_g2_vocos", "multi_conv", 2, V), ("oe_g1_gl", "one_each", 1, GL), ("oe_g2_gl", "one_each", 2, GL), ("oe_vocos", "one_each", 2, V))}}
LABEL_X = -0.75 if "--alle" in sys.argv else -0.62
TICKS_HZ = (100, 1000, 4000, 12_000)
INK, SUB, ACCENT = "#15201B", "#6B7A74", "#0F7B6C"
CM = 1 / 2.54

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arimo", "Arial", "DejaVu Sans"],
                     "font.size": 6.5, "text.color": INK, "axes.labelcolor": INK, "xtick.color": SUB,
                     "ytick.color": SUB, "axes.edgecolor": SUB, "axes.linewidth": 0.5, "pdf.fonttype": 42})


def audio(art, k):
    if PAARE and k in ("mc_gl", "mc_vocos", "oe_vocos"):
        return SRC / f"audio/abb_6_7/{art}_{k}.wav"
    p = SRC / f"audio/{art}_{k}.wav"
    return p if p.exists() else SRC / f"rufe_auswahl/weitere/{art}_{k}.wav"


def mel_pos(hz):
    m = librosa.hz_to_mel(np.array([hz, MEL["fmin"], MEL["fmax"]], dtype=float))
    return (m[0] - m[1]) / (m[2] - m[1]) * MEL["n_mels"]


def main():
    credits = json.load(open(SRC / "tools/assets.json"))
    fig, axes = plt.subplots(len(ARTEN), len(SETS), figsize=(15 * CM, 8.6 * CM), sharey=True)
    fig.subplots_adjust(left=0.2, right=0.905, top=0.86, bottom=0.085, wspace=0.1, hspace=0.3)
    for i, (art, name) in enumerate(ARTEN.items()):
        for j, (k, head) in enumerate(SETS.items()):
            y, sr = sf.read(audio(art, k))
            S = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, **MEL), ref=np.max)
            ax = axes[i, j]
            im = ax.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0, interpolation="nearest",
                           extent=(0, len(y) / sr, 0, MEL["n_mels"]))
            ax.set_yticks([mel_pos(f) for f in TICKS_HZ], [f"{f / 1000:g}".replace(".", ",") for f in TICKS_HZ])
            ax.set_xticks(np.arange(0.2, len(y) / sr - 0.05, 0.2))
            ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))
            ax.tick_params(length=2, width=0.5, pad=1.5)
            if k == "echt":
                plt.setp(ax.spines.values(), color=ACCENT, linewidth=1.2)
            if i == 0:
                ax.text(0, 1.36, head[0], transform=ax.transAxes, fontweight="bold", va="bottom", fontsize=6,
                        color=ACCENT if k == "echt" else INK)
                ax.text(0, 1.05, head[1], transform=ax.transAxes, va="bottom", color=SUB, fontsize=5.5, linespacing=1.1)
            if i == len(ARTEN) - 1:
                ax.set_xlabel("Zeit (s)", labelpad=1)
        c = credits[art]
        axes[i, 0].set_ylabel("Frequenz (kHz)", labelpad=2)
        axes[i, 0].text(LABEL_X, 0.95, name, transform=axes[i, 0].transAxes, fontweight="bold", ha="right", va="top", fontsize=6.5)
        rec = c["rec"].title() if c["rec"].isupper() or c["rec"].split()[-1].isupper() else c["rec"]
        axes[i, 0].text(LABEL_X, 0.3, f"{c['xc']}\n{rec}".replace("Bioacoustics ", "Bioacoustics\n"),
                        transform=axes[i, 0].transAxes, ha="right", va="center", color=SUB, fontsize=5.5)
    cb = fig.colorbar(im, cax=fig.add_axes([0.925, 0.085, 0.012, 0.775]))
    cb.set_label("Pegel unter dem Maximum des Rufs (dB)", labelpad=2)
    cb.ax.tick_params(length=2, width=0.5)
    cb.outline.set_linewidth(0.5)
    fig.savefig(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

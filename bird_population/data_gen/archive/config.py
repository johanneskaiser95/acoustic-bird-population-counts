"""Paths, species and the spectrogram format shared by every stage of the text-to-bird-call generator.

Training material = the isolated call snippets that approaches/archived/experiments/synthetic/prepare.py cut from
Xeno-Canto (data/synthetic_dev/snippets, 32 kHz, 0.12-1.5 s, kept only where ARIA heard the species). iNaturalist
snippets (data/synthetic_eval) are the source-disjoint test for flamingo and hadada. Everything generated goes to
data/data_gen/ (gitignored); this folder holds code and results/ only.
"""
from __future__ import annotations
import hashlib, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
APPR = ROOT / "approaches"
BASE = APPR / "baseline"
VENV = Path(os.environ.get("BASELINE_VENV", "/home/johannes/projects/birds_counting/.venv"))
XC = ROOT / "data/synthetic_dev"          # snippets/<species>/, background/
INAT = ROOT / "data/synthetic_eval"
WORK = ROOT / "data/data_gen"
RESULTS = HERE / "results"

SR = 32_000
N_FFT, HOP = 512, 128                      # 62.5 Hz bins, 4 ms frames: fine enough for quelea chatter, invertible by Griffin-Lim
F_BINS = 256                               # bins 1..256 = 62.5 Hz .. 16 kHz (DC dropped)
T_FRAMES = 384                             # canvas 1.536 s, longest snippet is 1.5 s
CANVAS = (T_FRAMES - 1) * HOP              # samples that give exactly T_FRAMES frames with center=True
REF_RMS = 0.05                             # loudness every call is normalised to (as experiments/synthetic/build.py)
LOG_FLOOR = -12.0                          # log-magnitude floor; spec = (log|S| - LOG_MID) / LOG_HALF in [-1, 1]
LOG_MID, LOG_HALF = -5.0, 7.0
MAX_PER_SPECIES = 12_000                   # flamingo/sparrow have 30k+; the cap keeps the rare species audible in training

# name -> ARIA label (common name as aria-inference writes it); the first three are the challenge species
SPECIES = {"flamingo": "Greater Flamingo", "quelea": "Red-billed Quelea", "hadada": "Hadada Ibis",
           "house_sparrow": "House Sparrow", "oystercatcher": "Eurasian Oystercatcher", "wigeon": "Eurasian Wigeon",
           "hoopoe": "Eurasian Hoopoe", "turtle_dove": "European Turtle-Dove"}
TARGET = ("flamingo", "quelea", "hadada")
N_TYPES = 6                                # call-type tokens ("phonemes") per species, k-means on the train snippets


def split_of(recording: str) -> str:
    """Deterministic split by source recording, so no recording (and no individual in it) crosses splits."""
    h = int(hashlib.md5(recording.encode()).hexdigest(), 16) % 100
    return "test" if h < 10 else "val" if h < 15 else "train"

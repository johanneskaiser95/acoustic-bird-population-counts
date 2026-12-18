"""Paths, species and the spectrogram format of the single- vs multi-species experiment (WP-E, workpackages/).

Training material is read, not rebuilt: the call snippets the archived prepare.py cut from Xeno-Canto
(data/data_gen/snippets.parquet + waves.npy, 6.9 GB). Everything this experiment produces stays in data_gen/:
work/ (models, audio, detector outputs; gitignored) and results/ (small tables).
"""
from __future__ import annotations
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / "approaches/baseline"
VENV = Path(os.environ.get("BASELINE_VENV", "/home/johannes/projects/birds_counting/.venv"))
INPUT = ROOT / "data/data_gen"            # snippets.parquet, waves.npy (archive/prepare.py)
XC = ROOT / "data/synthetic_dev"          # background/ for the aviary clips
WORK = HERE / "work"
RESULTS = HERE / "results"

SR = 32_000
N_FFT, HOP = 512, 128
F_BINS = 256
T_FRAMES = 384
CANVAS = (T_FRAMES - 1) * HOP
REF_RMS = 0.05
LOG_FLOOR = -12.0
LOG_MID, LOG_HALF = -5.0, 7.0
N_TYPES = 6

# name -> ARIA label; order = species id of the multi-species model (as the archive, so its cfm checkpoint loads)
SPECIES = {"flamingo": "Greater Flamingo", "quelea": "Red-billed Quelea", "hadada": "Hadada Ibis",
           "house_sparrow": "House Sparrow", "oystercatcher": "Eurasian Oystercatcher", "wigeon": "Eurasian Wigeon",
           "hoopoe": "Eurasian Hoopoe", "turtle_dove": "European Turtle-Dove"}
SCI = {"flamingo": "Phoenicopterus roseus", "quelea": "Quelea quelea", "hadada": "Bostrychia hagedash",
       "house_sparrow": "Passer domesticus", "oystercatcher": "Haematopus ostralegus", "wigeon": "Mareca penelope",
       "hoopoe": "Upupa epops", "turtle_dove": "Streptopelia turtur"}
EBIRD = {"flamingo": "grefla3", "quelea": "rebque1", "hadada": "hadibi1", "house_sparrow": "houspa",
         "oystercatcher": "euroys1", "wigeon": "eurwig", "hoopoe": "hoopoe", "turtle_dove": "eutdov"}

BUDGET = 25_000                           # steps of one multi-species run (the archived cfm)
SEEDS = (0, 1, 2)
THIN = ("flamingo", "house_sparrow")      # the species train.py --subsample thins (WP-F-09: the two at the 12 000-call cap)
